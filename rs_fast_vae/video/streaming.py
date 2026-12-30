"""Optional long-clip policy. Keep the stripe exchange and RGB video in RAM.
Only re-copy the low-resolution boundary between stripes and attention.
The GPU and host-side asynchronous copies use the same ordered CUDA stream.
"""

import torch
from comfy.ldm.wan import vae as wan

from . import require
from .stripes import ranges


def stage(x):
    x = x.contiguous()
    return torch.empty_like(x, device="cpu", pin_memory=True).copy_(x, non_blocking=True)


def output_shape(m, zshape):
    b, c, t, h, w = zshape
    return b, 3, 4 * (t - 1) + 1, h * 8, w * 8


def decode_stream(m, z, output_buffer, reset, count):
    x = m.conv2(z)
    dec = m.decoder
    cache = [None] * wan.count_cache_layers(dec)
    w = x.shape[-1] * 2
    bands = list(ranges(w, count, 6))
    bank = [[] for _ in bands]
    for i in range(1 + x.shape[2] // 2):
        part = x[:, :, :1] if not i else x[:, :, 2 * i - 1 : 2 * i + 1]
        chunks = dec(part, feat_cache=cache, feat_idx=[0])
        for group, (_, _, lo, hi) in zip(bank, bands, strict=True):
            group.extend(stage(chunk[..., lo:hi]) for chunk in chunks)
        del chunks
    del cache, part
    frames = (x.shape[2] - 1) * 4 + 1
    # Assemble in CPU memory after all async copies, then widen BF16 to FP32.
    packed = []
    for group, (start, end, lo, _hi) in zip(bank, bands, strict=True):
        cache = [None] * wan.count_cache_layers(dec)
        parts = []
        for feat in group:
            clip = feat.to(x.device, non_blocking=True)
            out = []
            wan.Decoder3d.run_up(dec, 7, [clip], cache, [0], out)
            parts.extend(stage(f[..., 4 * (start - lo) : 4 * (end - lo)]) for f in out)
            del out, clip
        require(sum(f.size(2) for f in parts) == frames)
        group.clear()
        packed.append((start, end, parts))
        reset()
        del cache
    torch.cuda.current_stream(x.device).synchronize()
    raw = torch.empty(output_buffer.shape, device="cpu", dtype=z.dtype)
    for start, end, parts in packed:
        t = 0
        for part in parts:
            raw[:, :, t : t + part.size(2), :, 4 * start : 4 * end].copy_(part)
            t += part.size(2)
    output_buffer.copy_(raw)
    return raw


def encode_stream(m, x, device, reset, count):
    enc = m.encoder
    w = x.size(-1) // 4
    bank = []
    require(x.device.type == "cpu")
    for start, end, lo, hi in ranges(w, count, 5):
        cache = [None] * wan.count_cache_layers(enc)
        t = 0
        for i in range(1 + (x.size(2) - 1) // 2):
            last = i == (x.size(2) - 1) // 2
            clip = (x[:, :, :1] if not i else x[:, :, 2 * i - 1 : 2 * i + 1])[..., 4 * lo : 4 * hi]
            clip = clip.contiguous().to(device, non_blocking=True)
            q = enc.conv1(clip, cache[0])
            cache[0] = clip
            idx = [1]
            for k in range(6):
                q = enc.downsamples[k](q, cache, idx, final=last)
            if q is not None:
                if start == 0:
                    bank.append([])
                bank[t].append(stage(q[..., start - lo : end - lo]))
                t += 1
            del clip, q
        reset()
        del cache
        require(t == len(bank))
    cache = [None] * wan.count_cache_layers(enc)
    out = []
    for i, segments in enumerate(bank):
        q = torch.cat([s.to(device, non_blocking=True) for s in segments], -1)
        last = i == len(bank) - 1 and i > 0
        idx = [0]
        for k in range(6, len(enc.downsamples)):
            q = enc.downsamples[k](q, cache, idx, final=last)
            if q is None:
                break
        if q is None:
            continue
        for layer in enc.middle:
            q = layer(q, cache, idx, final=last)
        q = enc.head[1](enc.head[0](q))
        out.append(enc.head[2](q, cache[idx[0]]))
        cache[idx[0]] = q
    return m.conv1(torch.cat(out, 2)).chunk(2, dim=1)[0]
