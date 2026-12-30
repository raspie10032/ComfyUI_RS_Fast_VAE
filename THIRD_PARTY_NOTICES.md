# Sources and acknowledgments

RS Fast VAE is distributed under GPL-3.0-only. This project was separated from the Wan inference path of RS Codec Boost. It ships the extension code, CUDA programs compiled from the sources in this tree, the build scripts and synthetic benchmark records. It contains no model weights.

- [ComfyUI](https://github.com/Comfy-Org/ComfyUI/tree/a75193d3fb7218b5bc53d8be6f2542a6cbcc5def), ComfyUI contributors, GNU GPL v3. The in-memory wrappers adapt the single-image I/O sequence in `comfy/sd.py`. The test harness follows the dispatcher cleanup in `execution.py`. These adaptations add guarded dispatch, different transfer and buffer handling, and isolated benchmark calls. The original files remain part of the host installation.
- The WanVAE architecture in `comfy/ldm/wan/vae.py` credits [Wan2.1](https://github.com/Wan-Video/Wan2.1/blob/main/wan/modules/vae.py). Copyright 2024–2025 The Alibaba Wan Team Authors. All rights reserved. The extension calls the host's model and implements a specialized single-frame execution path.
- [PyTorch](https://github.com/pytorch/pytorch), [Triton](https://github.com/triton-lang/triton), and [CUDA Python](https://github.com/NVIDIA/cuda-python) are external runtime or build dependencies. Users provide their own ComfyUI environment, NVIDIA driver and VAEs.
