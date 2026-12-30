## 0.2.0

- Adds experimental video encoding and decoding for compatible Wan 2.1, Wan 2.2 and HunyuanVideo VAEs in ComfyUI's built-in nodes. The long-clip Wan 2.1 streaming path uses extra pinned system RAM.
- Adjusts the workspace requested for eligible video and Qwen Image 2.1 calls. Set `RS_FAST_VAE_MEMORY=native` to keep ComfyUI's original estimates.
- Uses CUDA context IDs for kernel caches, declares the cuDNN function signatures and isolates failures during optional provider registration.
- Includes staged pixel transfers in strict validation. The video measurements in the repository were collected before integration.

## 0.1.1

- Adds single-image Qwen Image 2.1 VAE acceleration to ComfyUI's default Encode and Decode nodes.
- Chooses between native execution, direct I/O, operator optimizations, and optional Wan CUDA kernels without a fixed list of resolutions.
- Streams decoder rows, reduces unnecessary encoder padding copies, and improves GPU memory reuse with cudaMallocAsync.
- Adds a portable mode and native-output verification with RS_FAST_VAE=strict. No workflow changes or extra model downloads required.

The dev42 Qwen Image 2.1 tests matched native output bytes in 24/24 standard cases. Speed ranged from 1.287× to 1.631× on the two tested GPUs. Some irregular inputs can be slower. See the README for supported environments and measurement limits.
