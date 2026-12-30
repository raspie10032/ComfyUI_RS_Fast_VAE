"""Build with Triton 3.8, without loading any model data or running any inference."""

import json
import re
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import torch
import triton
from clean_debug import clean_debug
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from rs_fast_vae.spatial import add_bias
from rs_fast_vae.wan import aot, fast_ops, packing, rgb, stencil

if triton.__version__ != "3.8.0":
    raise RuntimeError("This launcher expects Triton 3.8.0")
major, minor = torch.cuda.get_device_capability()
sm = major * 10 + minor
assert sm in (89, 120)
dest = Path(aot.__file__).parent
manifest = {}


def build(fn, grid, args, opts):
    key, desc = aot.layout(fn, args, opts)
    if key in manifest:
        return
    signature = {}
    const = {}
    attrs = {}
    for i, (name, kind) in enumerate(zip(fn.arg_names, desc, strict=True)):
        if isinstance(kind, list):
            const[(i,)] = kind[1]
            signature[name] = "constexpr"
        else:
            signature[name] = kind
            if kind == "*bf16":
                attrs[(i,)] = [["tt.divisibility", 16]]
    src = ASTSource(fn, signature, const, attrs)
    binary = triton.compile(src, target=GPUTarget("cuda", sm, 32), options=opts)
    meta = binary.metadata
    assert not (meta.global_scratch_size or meta.profile_scratch_size or meta.num_ctas != 1)
    ptx = binary.asm["ptx"].split(".entry " + meta.name + "(")[1].split(")")[0]
    abi = re.findall(r"\.param\s+\.(\w+)", ptx)
    expected = [
        {"*bf16": "u64", "fp32": "f32", "i32": "u32"}[k] for k in desc if isinstance(k, str)
    ] + ["u64", "u64"]
    assert abi == expected, (abi, expected)
    file = f"sm{sm}-{len(manifest):03d}.cubin"
    (dest / file).write_bytes(clean_debug(binary.asm["cubin"]))
    manifest[key] = dict(file=file, name=meta.name, threads=32 * meta.num_warps, shared=meta.shared)
    print(file, fn.__name__, flush=True)


def buf(*shape):
    return torch.empty(shape, device="cuda", dtype=torch.bfloat16)


def enumerate_calls():
    ada = sm == 89
    rgb.rgb_projection(
        buf(1, 32, 32, 3).movedim(-1, 1).unsqueeze(2),
        buf(3, 3, 3, 96),
        buf(96),
        None if ada else buf(96),
    )
    for c in [96, 192, 384]:
        layer = SimpleNamespace(scale=c**0.5, gamma=buf(c))
        for n, act, bias in product([16, 20, 18, 17], [True, False], [None, buf(c)]):
            if (n % 4 or not act) and c != 384:
                continue
            fast_ops.run(buf(1, 1, n, c).movedim(-1, 1), layer, act, bias=bias, nchw_reduction=True)
        x = buf(1, 4, 4, c).movedim(-1, 1).unsqueeze(2)
        add_bias(x, buf(c), x)
        add_bias(x, buf(c))
        if c != 384:
            stencil.shortcut_projection(x, buf(2 * c, c, 1, 1, 1), buf(2 * c))
    for c, d in [(16, 16), (32, 32), (384, 1152), (384, 384)]:
        stencil.pointwise(buf(1, 16, 16, c).movedim(-1, 1), buf(d, c, 1, 1), buf(d))
    if not ada:
        for stride in (384, 1152):
            kv = buf(128, stride)[:, :384]
            packing.direct_pack(kv, kv)
    for stride, c, d in [
        (1, 16, 384),
        (1, 96, 3),
        (1, 192, 384),
        (1, 384, 32),
        (1, 96, 96),
        (1, 96, 192),
        (1, 192, 192),
        (1, 384, 384),
        (-2, 192, 96),
        (-2, 384, 192),
        (2, 96, 96),
        (2, 192, 192),
        (2, 384, 384),
    ]:
        groups = [32]
        if c == 16:
            groups = [16]
        elif d == 384 and stride == 1:
            groups = [32, 64]
        elif d in (384, 32) and ada:
            groups = [64]
        elif stride != 1 and d == 192:
            groups = [32, 64]
        for group, skip, apply in product(groups, [False, True], [False, True]):
            if (
                (stride != 1 and (skip or apply))
                or (apply and (d not in (96, 192) or (d == 192 and ada)))
                or (skip and (d in (32, 3) or c == 16))
            ):
                continue
            x = buf(1, 16, 16, c).movedim(-1, 1)
            res = buf(1, 16, 16, d).movedim(-1, 1) if skip else None
            stencil.spatial_conv(
                x, buf(d, c, 3, 3), buf(d), res, stride, group, gamma=buf(d) if apply else None
            )
    for c, parts, stride in [(192, 2, 1)] if ada else [(384, 2, 1), (384, 3, 1), (384, 3, 2)]:
        x = buf(1, 16, 16, c).movedim(-1, 1)
        for skip in [False] if stride == 2 else [False, True]:
            residual = buf(1, 16, 16, 384).movedim(-1, 1) if skip else None
            stencil.spatial_conv(x, buf(384, c, 3, 3), buf(384), residual, stride, 64, parts=parts)


with aot.use_kernels(build):
    enumerate_calls()
    from rs_fast_vae.point import dispatch

    for last in [False, True]:
        dispatch(
            build, buf(1, 768, 32, 32), buf(768, 768, 1, 1), buf(768), buf(1, 768, 32, 32), last
        )
    from rs_fast_vae.point import dispatch_store

    dispatch_store(
        build,
        buf(1, 288, 1, 32, 32),
        buf(144, 288, 1, 1, 1),
        buf(144),
        buf(1, 144, 1, 32, 32),
        buf(1, 144, 1, 32, 32),
        buf(144),
        0,
    )
if sm == 120:
    from rs_fast_vae.direct import SPLITS
    from rs_fast_vae.direct import dispatch as direct_dispatch

    for c, d, parts in sorted(SPLITS):
        direct_dispatch(
            build, buf(1, c, 1, 32, 32), buf(d, c, 1, 3, 3), buf(1, d, 1, 32, 32), False, parts
        )
    for channels in (288, 576):
        direct_dispatch(
            build,
            buf(1, channels, 32, 32),
            buf(channels, channels, 3, 3),
            buf(1, channels, 64, 64),
            True,
        )
(dest / f"sm{sm}.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
