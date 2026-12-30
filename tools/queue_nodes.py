"""Fresh VAELoader then exactly one default VAE node per case, in an isolated process."""
# ruff: noqa: E402

import gc
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import weakref
from pathlib import Path

from native_goal import SIZES

MODE, filename = sys.argv[1:]
SERIES = os.getenv("RS_FIRST", "encode")
assert SERIES in ("encode", "decode", "edge")
edge = SERIES == "edge"
if not __debug__ or MODE not in {"stock", "single"}:
    raise ValueError("Expected stock or single, without -O")
root = Path(os.environ["C"])
paths = {"comfy.sd": "comfy/sd.py", "comfy.ldm.wan.vae": "comfy/ldm/wan/vae.py"}
commit = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
assert commit == "a75193d3fb7218b5bc53d8be6f2542a6cbcc5def"
assert not Path(filename).exists()
run = tempfile.TemporaryDirectory()
base = Path(run.name)


sys.path.insert(0, str(root))
sys.argv = [sys.argv[0], "--disable-all-custom-nodes", "--cache-none"]
for n in ["user", "temp", "input", "output"]:
    (base / n).mkdir()
    sys.argv += ["--" + n + "-directory", str(base / n)]
os.environ["RS_FAST_VAE"] = "auto" if edge and MODE == "single" else MODE
import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()
import cuda_malloc  # noqa: E402,F401
import main  # noqa: E402,F401

# isort: split
import comfy.memory_management  # noqa: E402
import nodes  # noqa: E402
import torch  # noqa: E402

for name, p in paths.items():
    assert Path(sys.modules[name].__file__).resolve() == (root / p).resolve()
import asyncio

import comfy.ldm.wan.vae as wan
import comfy.model_management as mm
import comfy.model_prefetch
import comfy_aimdo.model_vbar
import comfyui_version
import execution
import folder_paths
import triton

loop = asyncio.new_event_loop()
plugin = Path(__file__).resolve().parents[1]
if MODE == "single":
    assert loop.run_until_complete(nodes.load_custom_node(str(plugin)))
    assert getattr(sys.modules["comfy.sd"].VAE, "_rs_fast_vae_installed", False)
else:
    assert not hasattr(sys.modules["comfy.sd"].VAE, "_rs_fast_vae_installed")
    assert not hasattr(wan.WanVAE, "_encode_native")


def call(node, params):
    # Use execution.py's actual node dispatcher, including the teardown normally
    # performed by execution.execute. Nothing from the previous node is retained.
    try:
        outputs, _, subgraph, pending = loop.run_until_complete(
            execution.get_output_data("fresh", node.FUNCTION, node, params)
        )
        assert not subgraph and not pending
        return outputs[0][0]
    finally:
        if comfy.memory_management.aimdo_enabled:
            comfy.model_prefetch.cleanup_prefetch_queues()
            mm.reset_cast_buffers()
            for model in mm.loaded_models():
                if model is not None and model.is_dynamic():
                    model.model.dynamic_pins[model.load_device]["active"] = False
            comfy_aimdo.model_vbar.vbars_reset_watermark_limits()
        mm.cleanup_ephemeral_models()


def digest(a):
    return hashlib.sha256(a.contiguous().cpu().numpy().tobytes()).hexdigest()


models = ["Anima/qwen_image_vae.safetensors", "wan_2.1_vae.safetensors"]
data = dict(
    env=dict(
        scope="ComfyUI.get_output_data+cleanup",
        commit=commit,
        comfy=comfyui_version.__version__,
        batch=1,
        gpu=torch.cuda.get_device_name(),
        allocator=torch.cuda.get_allocator_backend(),
        threads=torch.get_num_threads(),
        dynamic=comfy.memory_management.aimdo_enabled,
        torch=torch.__version__,
        cudnn=torch.backends.cudnn.version(),
        triton=triton.__version__,
        flags=["--disable-all-custom-nodes", "--cache-none"],
    ),
    mode=MODE,
    implementation={
        name: hashlib.sha256(Path(sys.modules[name].__file__).read_bytes()).hexdigest()
        for name in (*paths, "nodes", "execution")
    },
    results=[],
)
sizes = [(2040, 2040), (1024, 1024), (2048, 2048)]
sizes += [pair for pair in SIZES if pair not in sizes]
if edge:
    sizes = [(1024, 1024), (1000, 1008), (768, 768), (1152, 896), (1024, 992)]


def run(name, direction, h, w, seed):
    assert not mm.current_loaded_models
    gen = torch.Generator().manual_seed(seed)
    encode = direction == "encode"
    x = (
        torch.rand(1, h, w, 3, generator=gen)
        if encode
        else torch.randn(1, 16, 1, h // 8, w // 8, generator=gen)
    )
    if edge:
        if encode:
            if h == 1024 and w == 1024:
                x.fill_(0.5)
            elif h == 768:
                x.zero_()
            elif h == 1000:
                x.fill_(1.0)
            elif h == 1152:
                x.copy_(torch.linspace(0, 1, w)[None, None, :, None])
            else:
                x[:, 1::2, ::2, :] = 0.5
        else:
            if h == 1024 and w == 1024:
                x.zero_()
            elif h == 768:
                x.fill_(1)
            elif h == 1000:
                x.fill_(0.25)
            elif h == 1152:
                x.copy_(torch.linspace(-1, 1, w // 8))
            else:
                x[:, :, 0, ::2, ::2] = 0.0
    before = digest(x)
    loader = nodes.VAELoader()
    op = nodes.VAEEncode() if encode else nodes.VAEDecode()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter_ns()
    v = call(loader, {"vae_name": [name]})
    loaded = time.perf_counter_ns()
    y = (
        call(op, {"vae": [v], "pixels": [x]})["samples"]
        if encode
        else call(op, {"vae": [v], "samples": [{"samples": x}]})
    )
    torch.cuda.synchronize()
    stop = time.perf_counter_ns()
    peak = torch.cuda.max_memory_allocated() / 2**20
    m = v.first_stage_model
    assert type(m) is wan.WanVAE and v.vae_dtype == torch.bfloat16
    guard = getattr(m, "_rs_fast_vae", None)
    assert (guard is None) == (MODE == "stock")
    assert x.device.type == "cpu" and before == digest(x)
    assert torch.isfinite(y).all() and y.dtype == torch.float32
    stat = dict(guard.stats) if guard else {}
    entry = dict(
        model=name,
        direction=direction,
        h=h,
        w=w,
        seed=seed,
        input_hash=before,
        output_hash=digest(y),
        output_shape=list(y.shape),
        output_dtype=str(y.dtype),
        dtype=str(v.vae_dtype),
        stats=stat,
        total_ms=(stop - start) * 1e-6,
        loader_ms=(loaded - start) * 1e-6,
        node_ms=(stop - loaded) * 1e-6,
        peak_mib=peak,
    )
    print("FRESH", MODE, name, h, w, direction, round(entry["total_ms"], 2), stat, flush=True)
    return weakref.ref(m), entry


reverse = SERIES == "decode"
if reverse:
    sizes = [(1024, 1024), (768, 768), (2048, 2048), (1000, 1008)]


def measure(name, direction, h, w, seed):
    ref, entry = run(name, direction, h, w, seed)
    mm.unload_all_models()
    mm.cleanup_models_gc()
    gc.collect()
    mm.cleanup_models()
    torch.cuda.synchronize()
    assert not mm.current_loaded_models and ref() is None and not mm.DIRTY_MMAPS, (
        "model still alive"
    )
    entry["released"] = True
    data["results"].append(entry)
    assert MODE == "stock" or entry["stats"] == {"single": 1}, entry["stats"]
    Path(filename).write_text(json.dumps(data, indent=2) + "\n")


def finish():
    # File checksum outside the measured regions to avoid pre-reading the first model.
    data["env"]["weights"] = {
        n: hashlib.sha256(
            Path(folder_paths.get_full_path_or_raise("vae", n)).read_bytes()
        ).hexdigest()
        for n in models
    }
    Path(filename).write_text(json.dumps(data, indent=2) + "\n")
    if MODE == "single":
        src = plugin / "rs_fast_vae"
        data["package"] = {
            str(path.relative_to(src)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(src.rglob("*"))
            if path.suffix in {".py", ".cubin", ".cu", ".json"}
        }
        data["package"]["../__init__.py"] = hashlib.sha256(
            (plugin / "__init__.py").read_bytes()
        ).hexdigest()
        Path(filename).write_text(json.dumps(data, indent=2) + "\n")
    loop.close()


if __name__ == "__main__":
    with torch.inference_mode():
        for name in models[:1] if reverse else models:
            for h, w in sizes:
                for direction in ["decode", "encode"] if reverse else ["encode", "decode"]:
                    seed = (
                        (8881 if reverse else 1771)
                        + w * 10000
                        + h
                        + 100000000 * (models.index(name) + 2 * int(direction == "decode"))
                    )
                    measure(name, direction, h, w, seed)
        finish()
