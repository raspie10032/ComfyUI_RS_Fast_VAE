# RS Fast VAE 0.2.1

[한국어](README.ko.md) · [Installation ZIP and release notes](https://github.com/raspie10032/ComfyUI_RS_Fast_VAE/releases/tag/v0.2.1) · [Earlier image measurements](https://github.com/raspie10032/ComfyUI_RS_Fast_VAE/tree/v0.2.1/benchmarks/memory42)

RS Fast VAE optimizes ComfyUI’s built-in **VAE Encode** and **VAE Decode** for images and supported video clips. Keep the same workflow and VAE weights. There is no extra node to connect. The extension installs in memory, leaves ComfyUI source files alone and does not reuse images, latents or weights across queues.

**0.2.1 improves video fallback.** The extension skips Wan method replacements when the original ComfyUI implementation has changed. After a recoverable Triton compilation or launch failure, ComfyUI retries the entire clip on its native path.

Video support for compatible Wan 2.1, Wan 2.2 and HunyuanVideo VAEs remains experimental. The streaming path for selected long Wan 2.1 clips stores intermediate buffers in pinned system RAM to reduce VRAM use. In 0.2.1 the decoder writes each stripe directly into the final CPU buffer, eliminating a full-clip BF16 allocation of about 427 MiB at 1280×720 for 81 frames. Peak system RAM savings have not been measured.

For eligible video and Qwen Image 2.1 calls, the extension can lower ComfyUI's workspace request. This requires Dynamic VRAM, cudaMallocAsync, BF16 and CPU input and output, among other checks. Global memory reserves stay unchanged. [Routing and workspace details in Korean](https://github.com/raspie10032/ComfyUI_RS_Fast_VAE/tree/v0.2.1/benchmarks/video-probes)

Kernel caches now use CUDA context IDs to prevent stale handle reuse when the driver recycles a context address. Failure to register one optional provider no longer skips the remaining providers.

## Install or update

Choose one installation method. Restart ComfyUI after installing or updating. Keep only one copy under `custom_nodes`.

- **ComfyUI Manager** — Check the version available in the [Registry](https://registry.comfy.org/nodes/comfyui-rs-fast-vae). Use the ZIP or Git instructions below if 0.2.1 is unavailable.
- **Manual installation** — Extract the [installation ZIP](https://github.com/raspie10032/ComfyUI_RS_Fast_VAE/releases/download/v0.2.1/ComfyUI_RS_Fast_VAE-0.2.1.zip) into `ComfyUI/custom_nodes`. The resulting path should be `custom_nodes/ComfyUI_RS_Fast_VAE/__init__.py`. Move any old manual installation outside that directory first.
- **Git** — Run the following from the ComfyUI directory. For an existing clone, use `git -C custom_nodes/ComfyUI_RS_Fast_VAE pull --ff-only` instead.

```bash
git clone https://github.com/raspie10032/ComfyUI_RS_Fast_VAE.git custom_nodes/ComfyUI_RS_Fast_VAE
```

Use the existing ComfyUI Python environment (Python 3.11+). No model weights or replacement PyTorch packages are installed. If an older RS Codec Boost core patch is present, revert only that patch first.

## Check which route ran

Look for `RS Fast VAE installed in memory` in the startup log. Set environment variables before starting ComfyUI.

| Setting | Effect |
|---|---|
| `RS_FAST_VAE_LOG=1` | Show the route and counters for each call. `operators`, `io`, `wan-cuda` and `video-*` are optimization paths. `native` or `bypass` uses ComfyUI’s original call. When a workspace request is reduced, both sizes are logged in bytes. |
| `RS_FAST_VAE=auto` | Default. Estimate costs from the current input and available operations. No calibration run. |
| `RS_FAST_VAE=strict` | For eligible calls that select an optimization, compare the result with the original call and return the original output. This costs extra time and memory. |
| `RS_FAST_VAE=portable` | Request the common PyTorch path without the optional Wan CUDA provider. |
| `RS_FAST_VAE_MEMORY=native` | Keep ComfyUI’s original workspace estimate while retaining other optimizations. |
| `RS_FAST_VAE=off` | Disable the extension at startup. |

A route selection is an estimate. Timing varies by GPU, image size, runtime and load. For a clean baseline, disable the extension and restart. To uninstall, use Manager or move the extension out of `custom_nodes` and restart.

## Scope

- Inference with one image or one video clip. SD 1.5 and SDXL four-channel VAEs, training and text encoding are outside the scope of this extension.
- Video requires RGB output on CPU and 4n+1 frames. Width and height must each be multiples of 16 for Wan 2.2 or 8 for Wan 2.1 and supported HunyuanVideo VAEs. Spatial splitting is restricted to profiled orientations, sizes and frame counts. Other calls may use a single final concatenation, reduce I/O copies or run natively.
- Portable paths can operate without Triton. The optional kernels have narrower requirements. Wan 2.1 and the Qwen Image VAE often used with Anima can select the specialized 16-channel route. The 64-channel Qwen Image 2.1 VAE uses the operator path. The extension may leave some optimizations inactive if another wrapper is present.
- Tested on Linux, [ComfyUI 0.49.3](https://github.com/Comfy-Org/ComfyUI/commit/a75193d3fb7218b5bc53d8be6f2542a6cbcc5def), PyTorch `2.14.0+cu130`, cuDNN `92400`, Triton `3.8.0`, CUDA Python bindings and BF16 on RTX 4070 Ti SUPER and RTX 5060 Ti. Some kernels require these exact library versions and SM 89 or SM 120. Other environments may get only partial acceleration or retain the native path. Speed and bitwise equality are not guaranteed on untested inputs.
- The optional `point.py` projection path checks both compute capability and SM count. Its layout rules were tested with 8.9 / 66 SMs (RTX 4070 Ti SUPER) and 12.0 / 36 SMs (RTX 5060 Ti). Other configurations, including RTX 4090 and 5090, skip these projections. Other eligible optimizations remain available.

## Earlier measurements against native ComfyUI

The [video experiments](https://github.com/raspie10032/ComfyUI_RS_Fast_VAE/tree/v0.2.1/benchmarks/video-probes) predate integration. In a Wan 2.1 1280×720, 81-frame decode, two spatial strips with RAM staging reduced node time from 28.59 to 20.67 seconds. Sampled board-wide VRAM peaked at 10,737 vs 4,535 MiB, while peak pinned system RAM rose from 1,312 to 3,272 MiB. **The integrated 0.2.1 build has no new speed or offloading measurements.**

### Qwen Image 2.1 still images

The [dev42 dataset](https://github.com/raspie10032/ComfyUI_RS_Fast_VAE/blob/v0.1.1/benchmarks/memory42/comparison.csv) covers Qwen Image 2.1 at 1024×1024, 1040×976, 1440×1440 and 2048×2048 on both GPUs. Each trial loaded a fresh VAE and ran one native node with a synthetic input. Ratios use **native node time divided by accelerated node time**. Loader time and forced unload are excluded.

- **24/24** outputs matched byte for byte. Median **1.459×**, range **1.287–1.631×**. None reached 2×. All eight extra irregular inputs matched, but the first 1219×737 encode was slower on both GPUs.
- In a [separate memory study](https://github.com/raspie10032/ComfyUI_RS_Fast_VAE/blob/v0.1.1/benchmarks/memory42/vram.csv) on the RTX 5060 Ti at 2048×2048, sampled peak process memory for repeated decode fell from **6,028 to 2,740 MiB** (54.5%). Repeated RGB and RGBA encode fell from **4,076 to 3,540 MiB** (13.2%). Sampling at roughly 70 ms can miss short peaks.
- The older dev38 study recorded regressions relative to 0.1.0 on some [Wan and Anima cases](https://github.com/raspie10032/ComfyUI_RS_Fast_VAE/blob/v0.1.1/benchmarks/previous-152.csv).

[Build and verification](tools/README.md) · [Source and full benchmark archive](https://github.com/raspie10032/ComfyUI_RS_Fast_VAE/tree/v0.2.1) · [GPL-3.0-only](LICENSE) · [Acknowledgments](THIRD_PARTY_NOTICES.md)
