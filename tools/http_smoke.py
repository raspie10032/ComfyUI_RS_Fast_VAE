import ast
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

root = Path.cwd()
setting = os.getenv("RS_TEST_MODE", "auto")
if setting not in ("auto", "portable", "strict"):
    raise ValueError("RS_TEST_MODE must be auto, portable or strict")
model = os.getenv("RS_TEST_MODEL", "Anima/qwen_image_vae.safetensors")
width = int(os.getenv("RS_TEST_WIDTH", "1000"))
height = int(os.getenv("RS_TEST_HEIGHT", "1000"))
expected = os.getenv("RS_TEST_EXPECT", "single" if setting == "auto" else "portable")
if expected not in ("single", "portable"):
    raise ValueError("RS_TEST_EXPECT must be single or portable")
if not __debug__:
    raise RuntimeError("Run the smoke test without -O")
if any((root / f"queue-smoke.{ext}").exists() for ext in ("json", "log")):
    raise FileExistsError("Use a fresh working directory")
with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
base = "http://127.0.0.1:" + str(port)


def fetch(endpoint, data=None):
    req = urllib.request.Request(
        base + endpoint,
        data=None if data is None else json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
    )
    return json.load(urllib.request.urlopen(req, timeout=5))


with tempfile.TemporaryDirectory(dir=root) as tmp:
    args = [
        sys.executable,
        "main.py",
        "--port",
        str(port),
        "--listen",
        "127.0.0.1",
        "--disable-all-custom-nodes",
        "--whitelist-custom-nodes",
        "ComfyUI_RS_Fast_VAE",
        "--cache-none",
        "--disable-auto-launch",
        "--disable-assets",
        "--database-url",
        "sqlite:///" + tmp + "/db.sqlite",
    ]
    if os.getenv("RS_TEST_CHECKOUT") == "1":
        # Validate the selected checkout in isolation before installing it.
        custom = Path(tmp) / "custom_nodes"
        custom.mkdir()
        (custom / "ComfyUI_RS_Fast_VAE").symlink_to(
            Path(__file__).resolve().parents[1], target_is_directory=True
        )
        (Path(tmp) / "models").symlink_to(
            Path(os.environ["C"]) / "models", target_is_directory=True
        )
        args.extend(["--base-directory", tmp])
    if os.environ.get("RS_EXTRA_VAE"):
        config = Path(tmp) / "extra-vae.yaml"
        config.write_text(
            json.dumps({"local": {"vae": str(Path(os.environ["RS_EXTRA_VAE"]).resolve())}})
        )
        args.extend(["--extra-model-paths-config", str(config)])
    if os.getenv("RS_TEST_NATIVE_ALLOCATOR") == "1":
        args.append("--disable-cuda-malloc")
    for part in ["input", "output", "temp", "user"]:
        path = Path(tmp) / part
        path.mkdir()
        args.extend(["--" + part + "-directory", str(path)])
    with (root / "queue-smoke.log").open("w") as f:
        pr = subprocess.Popen(
            args,
            cwd=os.environ["C"],
            stdout=f,
            stderr=subprocess.STDOUT,
            env={**os.environ, "RS_FAST_VAE_LOG": "1", "RS_FAST_VAE": setting},
        )
        try:
            for _ in range(180):
                if pr.poll() is not None:
                    raise RuntimeError("Startup aborted")
                try:
                    env = fetch("/system_stats")
                    break
                except OSError:
                    time.sleep(0.25)
            else:
                raise RuntimeError("server timed out")
            good = []
            for color in [0x808080, 0x587593]:
                workflow = {
                    "1": dict(class_type="VAELoader", inputs={"vae_name": model}),
                    "2": dict(
                        class_type="EmptyImage",
                        inputs={"width": width, "height": height, "batch_size": 1, "color": color},
                    ),
                    "3": dict(class_type="VAEEncode", inputs={"pixels": ["2", 0], "vae": ["1", 0]}),
                    "4": dict(
                        class_type="VAEDecode", inputs={"samples": ["3", 0], "vae": ["1", 0]}
                    ),
                    "5": dict(class_type="PreviewImage", inputs={"images": ["4", 0]}),
                }
                job = fetch("/prompt", dict(prompt=workflow))
                key = job["prompt_id"]
                for _ in range(400):
                    resp = fetch("/history/" + key)
                    if key in resp:
                        break
                    time.sleep(0.1)
                else:
                    raise TimeoutError("Queue did not finish within 40 seconds")
                status = resp[key]["status"]
                assert status["status_str"] == "success" and resp[key]["outputs"]["5"]["images"], (
                    status
                )
                good.append(color)
                print("success", color, flush=True)
        finally:
            pr.terminate()
            try:
                pr.wait(timeout=8)
            except subprocess.TimeoutExpired:
                pr.kill()
                pr.wait()
    lines = [
        line[line.index("RS Fast VAE") :]
        for line in (root / "queue-smoke.log").read_text().splitlines()
        if "RS Fast VAE encode " in line or "RS Fast VAE decode " in line
    ]
    print(lines)
    assert len(lines) == 4, lines
    for line, op in zip(lines, ["encode", "decode"] * 2, strict=True):
        counters = ast.literal_eval(line.split("RS Fast VAE " + op + " ", 1)[1])
        assert counters.get(expected) == 1 and not (
            set(counters) & {"errors", "bypass", "oom", "mismatch"}
        ), line
        assert counters.get("checks", 0) == int(setting == "strict"), line
        if expected == "portable":
            assert any(
                name not in ("checks", "portable", "omitted_weight_bytes") and count > 0
                for name, count in counters.items()
            ), line
        if setting == "portable":
            assert "norm_fused" not in counters, line
    (root / "queue-smoke.json").write_text(
        json.dumps(
            dict(
                mode=setting,
                workflow=workflow,
                successful_colors=good,
                device=env["devices"][0]["name"],
                boost_log=lines,
            ),
            indent=2,
        )
        + "\n"
    )
