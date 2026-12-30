# Development and reproducibility

The bundled kernels are ready to use on [supported hosts](../README.md). Building is optional. The extension works from a checkout in ComfyUI's `custom_nodes`. Use Python 3.11 or later from the host environment and run the following commands in Bash from this repository.

## Verify existing measurements

Use the [v0.1.1 source tree](https://github.com/raspie10032/ComfyUI_RS_Fast_VAE/tree/v0.1.1) for tests and offline scoring. The Registry package omits tests, historical inputs and diagnostics. Relative to dev42, the runtime adds a preflight for two PyTorch APIs in `portable.py` and changes the version string in `rs_fast_vae/__init__.py`. The historical scorer checks the exact release hashes of both files and reconstructs their measured bytes in memory before comparing the original hashes. On the video development branch, historical scoring first restores the changed image sources from the pinned `benchmarks/v011-source-delta.zip` (commit `54d188c`). New measurements always use the actual working tree, including the new runtime modules.

```bash
export C=/absolute/path/to/ComfyUI
export PY="$C/.venv/bin/python"
export P="$PWD"
export OMP_NUM_THREADS=4 CUDA_DEVICE_ORDER=PCI_BUS_ID
"$PY" -m unittest discover -s tests -v
"$PY" tools/memory_goal.py  # dev42
"$PY" tools/tiles_goal.py  # dev41
"$PY" tools/bands_goal.py  # dev40
"$PY" tools/fusion_goal.py  # dev39
"$PY" tools/overall_goal.py  # dev38
```

Scoring runs offline. It checks recorded digests against the actual source, the extension entry point, the CUDA binaries and the two manifests. Exit 1 means at least one pair missed the goal. Exit 2 means all measured pairs passed and universal coverage is still incomplete. Exit 3 means invalid or incomplete data. The archived scores return 1 because the minimum 2× goal is not met. The unit tests have a separate exit status.

## Check CUDA context lifetimes

Run `PYTHONPATH=. "$PY" tools/check_cuda_contexts.py` in its own process with CUDA 13 Python bindings. Set `CUDA_VISIBLE_DEVICES` to select devices. The check creates three private contexts per supported GPU, looks up each function twice and checks that each cache misses once per context. Addresses may repeat. The offline tests also simulate address reuse deterministically. This diagnostic does not load a model or reset the GPU.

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

## Additional development checks

Rebuild the optional normalization and layout kernels with `"$PY" tools/build_norm.py 89 120`. The archived dev38 grader is `tools/overall_goal.py`. The native-only command above covers the legacy 152-case subset. The additional test inputs are defined by the case files under `benchmarks/sizes` and `benchmarks/portable`. Set `RS_CASES` to an absolute case file path and `RS_EXTRA_VAE` to an optional second VAE model directory for `queue_nodes.py`. Set `RS_CPU=1` for the CPU suite. The two portable-mode suites use the `portable` argument in place of `single`. For isolated HTTP testing from a development checkout use `RS_TEST_CHECKOUT=1`.

## dev41 orientation diagnostics

Run from this checkout with the ComfyUI Python environment and the variables above. These commands write new data outside the archived scores. The single-node turn check uses the last saved rectangle input and requires matching GPU, checkpoint and stock hashes. The schedule search is offline and uses JIT for candidate exploration. The extension uses the bundled kernels during inference.

```bash
R=$(mktemp -d)
export PYTHONPATH="$P"
for gpu in 0 1; do
  CUDA_VISIBLE_DEVICES=$gpu "$PY" tools/check_axes.py "$R/axis-$gpu.json"
  CUDA_VISIBLE_DEVICES=$gpu "$PY" tools/check_bridge.py "$R/wide-$gpu.json"
  CUDA_VISIBLE_DEVICES=$gpu "$PY" tools/check_tiles.py "$R/kernel-$gpu.json"
done
CUDA_VISIBLE_DEVICES=0 "$PY" tools/check_rotation.py "$R/rotation-0.json"
CUDA_VISIBLE_DEVICES=1 "$PY" tools/check_schedule.py "$R/schedule.json"
(
  cd "$C" || exit 1
  CUDA_VISIBLE_DEVICES=0 RS_CASES="$P/benchmarks/tiles41/rect-0/cases.json" "$PY" "$P/tools/check_node_turn.py" single "$R/node-turn-0.json"
)
```

## dev42 memory study

The offline scorer reads three separate 4MP series and two diagnostic variants plus a traced run. VAE nodes always use the same input sequence in the three main series. CSV times are relative to the first node in each process. Process memory samples come from nvidia-smi, indexed by PID during collection and anonymized to self/other in the archive. Only samples inside the node interval count. The fourth and fifth diagnostic calls are both decodes, whereas the three main series repeat decode, RGB encode and RGBA encode three times. Diagnostic timings are excluded from speed scores.

For a new capture set C, PY and P as above, run from the ComfyUI directory and select an idle device. Use a fresh directory per process. The probe requires CUDA runtime 13 and uses the default async pool on logical device zero. Use MODE=stock for the native control and MODE=single to test the extension. TRACE=1 adds module-level observations and perturbs timing. Never score that run. The released probe records the same three clock reads through a local timer adapter. The archived runs used inline timestamp capture.

```bash
export OUT=$(mktemp -d)
export RS_CASES="$OUT/cases.json" MODE=single CUDA_VISIBLE_DEVICES=1
"$PY" -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1]))[-3:]*3))' "$P/benchmarks/memory42/qwen21-1/cases.json" > "$RS_CASES"
(
  cd "$C" || exit
  nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=timestamp,pid,used_memory --format=csv,nounits -lms 70 > "$OUT/tasks.csv" &
  poller=$!
  trap 'kill "$poller" 2>/dev/null || true' EXIT
  "$PY" "$P/tools/memory_probe.py" > "$OUT/record.log" 2>&1 &
  job=$!
  echo "$job" > "$OUT/pid"
  wait "$job"
)
```

Convert local nvidia-smi timestamps to Unix nanoseconds in the machine's timezone, subtract the offset and the first begin_ns. Subtract that same begin_ns from all begin_ns/end_ns values in run.json. The archived samples.csv columns are relative t_ns, self (1 for the measured PID, 0 otherwise) and MiB. The pool record is current and peak reserved, current and peak used, current and peak PyTorch allocated, all MiB after cleanup, with high water marks reset before each fresh loader. The operator trace clock starts before the loader.
