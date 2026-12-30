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
            env={**os.environ, "RS_FAST_VAE_LOG": "1", "RS_FAST_VAE": "auto"},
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
            model = "Anima/qwen_image_vae.safetensors"
            good = []
            for color in [0x808080, 0x587593]:
                workflow = {
                    "1": dict(class_type="VAELoader", inputs={"vae_name": model}),
                    "2": dict(
                        class_type="EmptyImage",
                        inputs={"width": 1000, "height": 1000, "batch_size": 1, "color": color},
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
        line
        for line in (root / "queue-smoke.log").read_text().splitlines()
        if "RS Fast VAE encode " in line or "RS Fast VAE decode " in line
    ]
    print(lines)
    assert [line[line.index("RS Fast VAE") :] for line in lines] == [
        "RS Fast VAE encode {'single': 1}",
        "RS Fast VAE decode {'single': 2}",
    ] * 2, lines
    (root / "queue-smoke.json").write_text(
        json.dumps(
            dict(
                workflow=workflow,
                successful_colors=good,
                device=env["devices"][0]["name"],
                boost_log=lines,
            ),
            indent=2,
        )
        + "\n"
    )
