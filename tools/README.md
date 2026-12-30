# Development and reproducibility

The bundled kernels are ready to use on [supported hosts](../README.md). Building is optional. The extension works from a checkout in ComfyUI's `custom_nodes`. Use Python 3.11 or later from the host environment and run the following commands in Bash from this repository.

## Verify existing measurements

```bash
export C=/absolute/path/to/ComfyUI
export PY="$C/.venv/bin/python"
export P="$PWD"
export OMP_NUM_THREADS=4 CUDA_DEVICE_ORDER=PCI_BUS_ID
"$PY" -m unittest discover -s tests -v
"$PY" tools/native_goal.py
```

Scoring runs offline. It checks recorded digests against the actual source, the extension entry point, the 145 CUDA binaries and the two manifests. Exit 1 means at least one pair missed the goal. Exit 2 means all measured pairs passed and universal coverage is still incomplete. Exit 3 means invalid or incomplete data. Version 0.1.0 is expected to return 1. The unit tests have a separate exit status.

## Run with a local ComfyUI server

Use the exact directory name `ComfyUI_RS_Fast_VAE` in `custom_nodes`. Install the Qwen Image VAE at `Anima/qwen_image_vae.safetensors` relative to a configured VAE model directory. The smoke script runs a temporary localhost server with only this extension allowed, sends two independent jobs, writes a log and a JSON file in the current directory, and stops the temporary server. Choose the GPU index for your machine. Set `RS_TEST_NATIVE_ALLOCATOR=1` to use ComfyUI's `--disable-cuda-malloc`.

```bash
(cd "$(mktemp -d)" && CUDA_VISIBLE_DEVICES=0 "$PY" "$P/tools/http_smoke.py")
```

## Recreate the comparison

The scorer expects the [reference build and weights](native_reference.json), Git checkout of ComfyUI, working dynamic VRAM, an RTX 4070 Ti SUPER as GPU 0 and an RTX 5060 Ti as GPU 1. Checkpoint names follow the configured VAE directory. This test uses the ComfyUI dispatcher in isolated processes. No service needs to be running. Stock and accelerated runs load exactly the same core files. Only the accelerated process explicitly imports the extension. The test never rewrites the ComfyUI installation.

```bash
D=$(mktemp -d)
(
  set -e
  cd "$C"
  for gpu in 0 1; do
    for series in encode decode; do
      CUDA_VISIBLE_DEVICES=$gpu RS_FIRST=$series "$PY" "$P/tools/queue_nodes.py" stock "$D/nodes-$series-stock-$gpu.json"
      CUDA_VISIBLE_DEVICES=$gpu RS_FIRST=$series "$PY" "$P/tools/queue_nodes.py" single "$D/final-$series-single-$gpu.json"
    done
  done
  for mode in stock single; do
    CUDA_VISIBLE_DEVICES=0 RS_FIRST=edge "$PY" "$P/tools/queue_nodes.py" "$mode" "$D/edge-$mode-0.json" &
    first=$!
    CUDA_VISIBLE_DEVICES=1 RS_FIRST=edge "$PY" "$P/tools/queue_nodes.py" "$mode" "$D/edge-$mode-1.json" &
    second=$!
    wait "$first"
    wait "$second"
  done
) && "$PY" "$P/tools/native_goal.py" --data "$D" --write "$D"
```

## Rebuild CUDA programs

Work in a separate clean checkout. These commands replace the binaries and launch manifests in that checkout. The CUDA attention program is built with NVRTC and the spatial kernels with Triton 3.8.0. The latter enumerates launch signatures on each GPU without loading a checkpoint. Adjust device indices if necessary.

```bash
PYTHONPATH="$PWD" "$PY" tools/build_attention.py
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD" "$PY" tools/build_kernels.py
CUDA_VISIBLE_DEVICES=1 PYTHONPATH="$PWD" "$PY" tools/build_kernels.py
```

The original CUDA programs were compiled for RS Codec Boost and moved here with the single-image sources. Absolute local paths in Triton debug sections were removed from the distributed artifacts. Debug information, source layout and compiler builds can change binary hashes. A local rebuild invalidates the bundled measurement hashes. Check the build for local paths before distributing it and collect new measurements for any changed runtime.
