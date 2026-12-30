# RS Fast VAE for ComfyUI

[한국어](README.ko.md) · [Benchmark data and method](benchmarks/README.md) · [Source and build notes](tools/README.md)

An experimental accelerator for **single-image Wan 2.1 and Qwen Image VAEs**, including the Qwen Image VAE used by Anima. Install it as a ComfyUI extension and keep using the standard **VAE Encode** and **VAE Decode** nodes. There are no new nodes to wire up.

**Check compatibility first.** Version 0.1.0 targets two tested GPU models and a specific ComfyUI/PyTorch build. Other configurations continue through ComfyUI. A successful import alone does not mean a particular call was accelerated.

## Results for this extension

All **152 of 152** measured output hashes matched the unmodified ComfyUI nodes. **138 of 152** calls reached at least 2× speed. The slowest pair measured 1.495×. **The goal of 2× on every call remains unmet.** Normal mode computes once and does not verify every input.

| GPU | Native node | ≥2× with matching bits | Minimum speedup | Peak allocated VRAM saved |
|---|---|---:|---:|---:|
| RTX 4070 Ti SUPER | Encode | 27/28 | 1.721× | 39.7% |
| RTX 4070 Ti SUPER | Decode | 24/28 | 1.495× | 53.3% |
| RTX 5060 Ti | Encode | 23/28 | 1.902× | 39.7% |
| RTX 5060 Ti | Decode | 28/28 | 2.016× | 53.3% |

The table covers 112 primary pairs. Another 36 of 40 pairs reached 2× while both GPUs were busy. Each call used a freshly loaded VAE, a synthetic input, and one standard node invocation. Timings include transfers and synchronization. Loader time is excluded. The stock runs were saved separately and matched by input, weights, core and runtime. Each pair represents a single observation. [Inspect all timings, including the misses.](benchmarks/queue.csv)

## Compatibility

| Component | Accelerated configuration |
|---|---|
| ComfyUI | 0.49.3, [a75193d](https://github.com/Comfy-Org/ComfyUI/commit/a75193d3fb7218b5bc53d8be6f2542a6cbcc5def), unmodified `comfy/sd.py` and `comfy/ldm/wan/vae.py`, dynamic VRAM |
| Hardware | NVIDIA GeForce RTX 4070 Ti SUPER or RTX 5060 Ti. The guard checks the GPU name and compute capability. |
| Runtime | Linux tested, PyTorch `2.14.0+cu130`, Triton `3.8.0`, cuDNN version code `92400`, CUDA Python bindings (tested with `cuda-bindings 13.3.1`) |
| VAE | Native WanVAE with 16 latent channels, BF16, batch 1, one frame, default PyTorch VAE attention, CPU output |
| Layout | RGB input for encode, single-frame 5D latent for decode. Default processing, no seamless tiling, custom layer hooks or VAE patches. |

Validated **height × width** in pixels, in the order shown:

```text
768×768    768×1000    1000×1000   1000×1008
1016×1016  1024×992    1024×1024   1152×896
1440×1440  1760×1760   2040×2040   2048×2048
```

Other orientations and sizes, multi-frame video, tiled calls, other VAEs and text encoders have no accelerated kernels here. The checks use model structure. Only the two checkpoint hashes in the [reference file](tools/native_reference.json) were tested. Treat different weights as unverified.

## Install

Use the Python environment that runs ComfyUI. Check the table before installing. Avoid changing a working PyTorch stack just to try this experimental version.

```bash
cd /path/to/ComfyUI
git clone https://github.com/raspie10032/ComfyUI_RS_Fast_VAE.git custom_nodes/ComfyUI_RS_Fast_VAE
```

Restart ComfyUI. A compatible installation logs `RS Fast VAE installed in memory`. Set `RS_FAST_VAE_LOG=1` before starting ComfyUI to see actual dispatch. A rising `single` counter on the VAE means the optimized path returned an output. `bypass` or `errors` indicate fallback. Unmatched calls can also go directly to the stock method without a counter. The extension never edits core files. If a previous RS Codec Boost core patch is present, restore those two files to their original version first, preserving unrelated edits.

| Setting | Behavior |
|---|---|
| `RS_FAST_VAE=auto` (default) | One accelerated pass for eligible calls. `single` is an alias. |
| `RS_FAST_VAE=strict` | Compute both paths at the model boundary, compare bits and always return the native model result. This uses extra time and memory. |
| `RS_FAST_VAE=off` | Skip hook installation at startup. |

To uninstall, move the extension directory outside `custom_nodes` and restart ComfyUI. No model files are bundled or downloaded. No additional background service is required.

## What changes

The extension wraps ComfyUI's VAE constructor, image encode/decode methods and WanVAE dtype transfer in memory. It skips redundant placeholder conversion when the weights will be replaced, reduces single-frame convolution work, fuses parts of the spatial path and shortens buffer lifetimes. Precompiled CUDA kernels ship with their [sources](rs_fast_vae/wan) and [build tools](tools). GPU program handles and manifests can persist. The extension keeps no input, output, model weight or prior verification cache across calls.

## License

GPL-3.0-only. See [LICENSE](LICENSE) and [attributions](THIRD_PARTY_NOTICES.md).
