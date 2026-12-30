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
custom = os.environ.get("RS_CASES")
cpu = os.getenv("RS_CPU") == "1"
if cpu and not custom:
    raise ValueError("Use RS_CASES for portable CPU tests")
SERIES = os.getenv("RS_FIRST", "encode")
assert SERIES in ("encode", "decode", "edge")
edge = SERIES == "edge"
if not __debug__ or MODE not in (
    {"stock", "single", "portable"} if custom else {"stock", "single"}
):
    raise ValueError("Expected stock, single or (with RS_CASES) portable, without -O")
root = Path(os.environ["C"])
paths = {"comfy.sd": "comfy/sd.py", "comfy.ldm.wan.vae": "comfy/ldm/wan/vae.py"}
if custom:
    paths = {"comfy.sd": "comfy/sd.py"}
    for module, rel in (
        ("comfy.ops", "comfy/ops.py"),
        ("comfy.model_management", "comfy/model_management.py"),
        ("comfy.ldm.wan.vae", "comfy/ldm/wan/vae.py"),
        ("comfy.ldm.models.autoencoder", "comfy/ldm/models/autoencoder.py"),
        ("comfy.ldm.modules.diffusionmodules.model", "comfy/ldm/modules/diffusionmodules/model.py"),
    ):
        if (root / rel).is_file():
            paths[module] = rel
commit = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
assert custom or commit == "a75193d3fb7218b5bc53d8be6f2542a6cbcc5def"
assert not Path(filename).exists()
run = tempfile.TemporaryDirectory()
base = Path(run.name)


sys.path.insert(0, str(root))
sys.argv = [sys.argv[0], "--disable-all-custom-nodes", "--cache-none"]
fp16 = bool(custom and os.getenv("RS_FP16_INTERMEDIATES") == "1")
if fp16:
    sys.argv += ["--fp16-intermediates"]
if cpu:
    sys.argv += ["--cpu"]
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
    if custom and name not in sys.modules:
        continue
    assert Path(sys.modules[name].__file__).resolve() == (root / p).resolve()
import asyncio

if not custom:
    import comfy.ldm.wan.vae as wan
import comfy.model_management as mm
import comfy.model_prefetch
import comfy_aimdo.model_vbar
import comfyui_version
import execution
import folder_paths

try:
    import triton
except ImportError:
    triton = None


device = mm.get_torch_device()
backend = getattr(torch, device.type, None)
cuda = device.type == "cuda" and torch.cuda.is_available()
if not custom and not cuda:
    raise RuntimeError("Use RS_CASES for other devices")
if device.type != "cpu" and not callable(getattr(backend, "synchronize", None)):
    raise RuntimeError("Cannot synchronize the selected backend")


def sync():
    if device.type != "cpu":
        backend.synchronize()


loop = asyncio.new_event_loop()
plugin = Path(__file__).resolve().parents[1]
if MODE != "stock":
    assert loop.run_until_complete(nodes.load_custom_node(str(plugin)))
    assert getattr(sys.modules["comfy.sd"].VAE, "_rs_fast_vae_installed", False)
else:
    assert not hasattr(sys.modules["comfy.sd"].VAE, "_rs_fast_vae_installed")
    assert custom or not hasattr(wan.WanVAE, "_encode_native")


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
if custom:
    if os.getenv("RS_EXTRA_VAE"):
        folder_paths.add_model_folder_path("vae", os.environ["RS_EXTRA_VAE"])
    cases = json.loads(Path(custom).read_text())
    models = list(dict.fromkeys(c["model"] for c in cases))
data = dict(
    env=dict(
        scope="ComfyUI.get_output_data+cleanup",
        commit=commit,
        comfy=comfyui_version.__version__,
        batch=1,
        gpu=torch.cuda.get_device_name() if cuda else mm.get_torch_device_name(device),
        allocator=torch.cuda.get_allocator_backend()
        if cuda and not torch.version.hip
        else device.type,
        threads=torch.get_num_threads(),
        dynamic=comfy.memory_management.aimdo_enabled,
        torch=torch.__version__,
        cudnn=torch.backends.cudnn.version(),
        triton=getattr(triton, "__version__", None),
        flags=["--disable-all-custom-nodes", "--cache-none"],
    ),
    mode=MODE,
    implementation={
        name: hashlib.sha256(
            (root / paths[name] if name in paths else Path(sys.modules[name].__file__)).read_bytes()
        ).hexdigest()
        for name in (*paths, "nodes", "execution")
    },
    results=[],
)
if fp16:
    data["env"]["flags"].append("--fp16-intermediates")
if custom:
    data["env"].update(
        device_type=device.type,
        hip=torch.version.hip,
        cuda=torch.version.cuda,
        cpu_flag=cpu,
        harness=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    if any(
        c.get("batch", 1) != 1
        or c.get("pixel_channels", 3) not in (3, 4)
        or c.get("direction") not in ("encode", "decode")
        or (c["direction"] == "decode") != bool(c.get("latent"))
        for c in cases
    ):
        raise ValueError("Use batch 1, explicit latent dimensions for decode only")
sizes = [(2040, 2040), (1024, 1024), (2048, 2048)]
sizes += [pair for pair in SIZES if pair not in sizes]
if edge:
    sizes = [(1024, 1024), (1000, 1008), (768, 768), (1152, 896), (1024, 992)]


def run(name, direction, h, w, seed, latent=None, batch=1, pixel_channels=3):
    assert not mm.current_loaded_models
    gen = torch.Generator().manual_seed(seed)
    encode = direction == "encode"
    x = (
        torch.rand(batch, h, w, pixel_channels, generator=gen)
        if encode
        else torch.randn(batch, *(latent or [16, 1, h // 8, w // 8]), generator=gen)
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
    sync()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter_ns()
    v = call(loader, {"vae_name": [name]})
    loaded = time.perf_counter_ns()
    y = (
        call(op, {"vae": [v], "pixels": [x]})["samples"]
        if encode
        else call(op, {"vae": [v], "samples": [{"samples": x}]})
    )
    sync()
    stop = time.perf_counter_ns()
    peak = torch.cuda.max_memory_allocated() / 2**20 if cuda else None
    m = v.first_stage_model
    assert custom or type(m) is wan.WanVAE and v.vae_dtype == torch.bfloat16
    guard = getattr(m, "_rs_fast_vae", None)
    assert custom or (guard is None) == (MODE == "stock")
    assert x.device.type == "cpu" and before == digest(x)
    assert torch.isfinite(y).all() and y.dtype == (torch.float16 if fp16 else torch.float32)
    stat = dict(guard.stats) if guard else {}
    if custom:
        stat = getattr(v, "_rs_last_call", stat)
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
    if MODE != "stock":
        entry["selected_route"] = getattr(v, "_rs_selected_route", None)
    if custom:
        source = Path(sys.modules[type(m).__module__].__file__)
        data["implementation"][type(m).__module__] = hashlib.sha256(source.read_bytes()).hexdigest()
        if not encode:
            assert y.shape == (batch, h, w, pixel_channels), y.shape
        entry.update(
            pixel_channels=pixel_channels,
            batch=batch,
            latent=latent,
            input_shape=list(x.shape),
            architecture=type(m).__module__ + "." + type(m).__name__,
        )
    print("FRESH", MODE, name, h, w, direction, round(entry["total_ms"], 2), stat, flush=True)
    return weakref.ref(m), entry


reverse = SERIES == "decode"
if reverse:
    sizes = [(1024, 1024), (768, 768), (2048, 2048), (1000, 1008)]


def measure(name, direction, h, w, seed, **kwargs):
    ref, entry = run(name, direction, h, w, seed, **kwargs)
    mm.unload_all_models()
    mm.cleanup_models_gc()
    gc.collect()
    mm.cleanup_models()
    sync()
    assert not mm.current_loaded_models and ref() is None and not mm.DIRTY_MMAPS, (
        "model still alive"
    )
    entry["released"] = True
    data["results"].append(entry)
    assert custom or MODE == "stock" or entry["stats"] == {"single": 1}, entry["stats"]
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
    if MODE != "stock":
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
        if custom:
            for case in cases:
                measure(
                    case["model"],
                    case["direction"],
                    case["h"],
                    case["w"],
                    case["seed"],
                    latent=case.get("latent"),
                    batch=case.get("batch", 1),
                    pixel_channels=case.get("pixel_channels", 3),
                )
            finish()
            sys.exit(0)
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
