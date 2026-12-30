**Local development branch** · This branch adds experimental video routes and call-local workspace estimates. The release guide and measurements below cover the previous image release. [Development notes (Korean)](benchmarks/video-probes/README.ko.md)

# RS Fast VAE 0.1.1

[한국어](README.ko.md) · [Installation ZIP and release notes](https://github.com/raspie10032/ComfyUI_RS_Fast_VAE/releases/tag/v0.1.1) · [Measurements](https://github.com/raspie10032/ComfyUI_RS_Fast_VAE/tree/v0.1.1/benchmarks/memory42)

RS Fast VAE accelerates ComfyUI’s built-in **VAE Encode** and **VAE Decode** for single images. Keep the same workflow and VAE weights. There is no extra node to connect. The extension installs in memory, leaves ComfyUI source files alone and does not reuse images, latents or weights across queues.

**0.1.1 adds Qwen Image 2.1 support** and removes the fixed list of image sizes. It streams rows between decoder layers, avoids a full-resolution temporary buffer and can skip a padding copy in the encoder. Small transfers use the compute stream with cudaMallocAsync to reduce peak memory across repeated jobs.

## Install or update

Choose one installation method. Restart ComfyUI after installing or updating. Keep only one copy under `custom_nodes`.

- **ComfyUI Manager** — Search for **RS Fast VAE** (`comfyui-rs-fast-vae`) once the [Registry listing](https://registry.comfy.org/nodes/comfyui-rs-fast-vae) is available.
- **Manual installation** — Extract the [installation ZIP](https://github.com/raspie10032/ComfyUI_RS_Fast_VAE/releases/download/v0.1.1/ComfyUI_RS_Fast_VAE-0.1.1.zip) into `ComfyUI/custom_nodes`. The resulting path should be `custom_nodes/ComfyUI_RS_Fast_VAE/__init__.py`. Move any old manual installation outside that directory first.
- **Git** — Run the following from the ComfyUI directory. For an existing clone, use `git -C custom_nodes/ComfyUI_RS_Fast_VAE pull --ff-only` instead.

```bash
git clone https://github.com/raspie10032/ComfyUI_RS_Fast_VAE.git custom_nodes/ComfyUI_RS_Fast_VAE
```

Use the existing ComfyUI Python environment (Python 3.11+). No model weights or replacement PyTorch packages are installed. If an older RS Codec Boost core patch is present, revert only that patch first.

## Check which route ran

Look for `RS Fast VAE installed in memory` in the startup log. Set environment variables before starting ComfyUI.

| Setting | Effect |
|---|---|
| `RS_FAST_VAE_LOG=1` | Show the route and counters for each call. `operators`, `io` and `wan-cuda` are optimization paths. `native` or `bypass` uses ComfyUI’s original call. |
| `RS_FAST_VAE=auto` | Default. Estimate costs from the current input and available operations. No calibration run. |
| `RS_FAST_VAE=strict` | For eligible calls that select an optimization, compare the result with the original call and return the original output. This costs extra time and memory. |
| `RS_FAST_VAE=portable` | Request the common PyTorch path without the optional Wan CUDA provider. |
| `RS_FAST_VAE=off` | Disable the extension at startup. |

A route selection is an estimate. Timing varies by GPU, image size, runtime and load. For a clean baseline, disable the extension and restart. To uninstall, use Manager or move the extension out of `custom_nodes` and restart.

## Scope

- Single-image inference, batch 1. The router checks operations, shape, model state and runtime capabilities. Native cropping, layout restrictions and safe index limits still apply. Multi-frame video, SD 1.5 and SDXL four-channel VAEs, training and text encoding are outside the target.
- Portable paths can operate without Triton. The optional kernels have narrower requirements. Wan 2.1 and the Qwen Image VAE often used with Anima can select the specialized 16-channel route. The 64-channel Qwen Image 2.1 VAE uses the operator path. The extension may leave some optimizations inactive if another wrapper is present.
- Tested on Linux, [ComfyUI 0.49.3](https://github.com/Comfy-Org/ComfyUI/commit/a75193d3fb7218b5bc53d8be6f2542a6cbcc5def), PyTorch `2.14.0+cu130`, cuDNN `92400`, Triton `3.8.0`, CUDA Python bindings and BF16 on RTX 4070 Ti SUPER and RTX 5060 Ti. Some kernels require these exact library versions and SM 89 or SM 120. Other environments may get only partial acceleration or retain the native path. Speed and bitwise equality are not guaranteed on untested inputs.
- The optional `point.py` projection path checks both compute capability and SM count. Its layout rules were tested with 8.9 / 66 SMs (RTX 4070 Ti SUPER) and 12.0 / 36 SMs (RTX 5060 Ti). Other configurations, including RTX 4090 and 5090, skip these projections. Other eligible optimizations remain available.

## Results against native ComfyUI

The [dev42 dataset](https://github.com/raspie10032/ComfyUI_RS_Fast_VAE/blob/v0.1.1/benchmarks/memory42/comparison.csv) covers Qwen Image 2.1 at 1024×1024, 1040×976, 1440×1440 and 2048×2048 on both GPUs. Each trial loaded a fresh VAE and ran one native node with a synthetic input. Ratios use **native node time divided by accelerated node time**. Loader time and forced unload are excluded. The release adds compatibility checks for two PyTorch APIs and changes the version label. These numbers come from the archived build.

- **24/24** outputs matched byte for byte. Median **1.459×**, range **1.287–1.631×**. None reached 2×. All eight extra irregular inputs matched, but the first 1219×737 encode was slower on both GPUs.
- In a [separate memory study](https://github.com/raspie10032/ComfyUI_RS_Fast_VAE/blob/v0.1.1/benchmarks/memory42/vram.csv) on the RTX 5060 Ti at 2048×2048, sampled peak process memory for repeated decode fell from **6,028 to 2,740 MiB** (54.5%). Repeated RGB and RGBA encode fell from **4,076 to 3,540 MiB** (13.2%). Sampling at roughly 70 ms can miss short peaks.
- The older dev38 study recorded regressions relative to 0.1.0 on some [Wan and Anima cases](https://github.com/raspie10032/ComfyUI_RS_Fast_VAE/blob/v0.1.1/benchmarks/previous-152.csv). That full matrix was not repeated for this release. The release package passed two Anima workflow checks and two Qwen Image 2.1 strict-mode checks.

[Build and verification](tools/README.md) · [Source and full benchmark archive](https://github.com/raspie10032/ComfyUI_RS_Fast_VAE/tree/v0.1.1) · [GPL-3.0-only](LICENSE) · [Acknowledgments](THIRD_PARTY_NOTICES.md)
