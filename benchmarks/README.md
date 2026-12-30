# Native node comparison · RS Fast VAE 0.1.0

[All pairs](queue.csv) · [Verdict and every miss](verdict.json) · [Raw inputs to the scorer](queue/) · [Reference hashes](../tools/native_reference.json)

**152 matching output hashes, 138 passes at 2×, 14 misses.** The primary set had 102 passes out of 112. Running both GPUs concurrently on additional inputs yielded 36 out of 40. The worst primary result was a 768×768 Qwen Image decode on the RTX 4070 Ti SUPER, 94.710 ms stock and 63.353 ms accelerated. The target of at least 2× on every call is unmet.

## Measurement

1. Each observation starts with a fresh VAELoader and invokes either VAEEncode or VAEDecode through ComfyUI's `execution.get_output_data`. Each model is released before the next case. The OS file cache, driver state and loaded CUDA programs can persist. The `first_in_process` column marks the first case in a process.
2. The denominator and numerator use the same boundaries. Timing starts after the loader returns and ends after node cleanup and GPU synchronization. Host/device transfers are included. Disk/model loader time, HTTP, preview saving and forced unload before the next case are excluded. Peak memory is PyTorch peak allocated memory over loader and node, in MiB. It excludes allocator reservations and unrelated GPU usage.
3. A pair passes if the final FP32 tensor shapes, dtypes and SHA-256 digests of contiguous bytes match, and the unrounded stock time is at least twice the accelerated time. Each row is one observation. The scorer rejects changed inputs, missing cases, fallbacks, replays, mismatched core files or a changed extension. A fast loader cannot offset a slow node.
4. Stock measurements were retained from the earlier RS Codec Boost evaluation of the **unmodified** ComfyUI reference. This extension's measurements were run separately, using the identical recorded core, runtime, weights, synthetic inputs and dispatch boundaries. Stock and extension runs were not randomly interleaved. Background load, clock changes and driver warmup can affect the ratios. No model or previous VAE output is reused by the extension.
5. Both processes disable automatic custom node discovery and node caching. The accelerated harness explicitly loads this extension via ComfyUI's custom node loader. Both use CUDA's asynchronous allocator, dynamic VRAM, BF16 and batch 1.

The main series covers two GPU models, two checkpoints sharing the same architecture, two directions and twelve sizes (96 pairs). Another 16 pairs start a new process with decoding first and different synthetic inputs. The additional 40 pairs run both GPUs at once with flat, ramp and patterned inputs. These are distinct from the HTTP smoke tests.

## Independent server checks

Two different constant images passed through VAELoader → VAEEncode → VAEDecode → PreviewImage in two separate queues on each isolated localhost server with node caching disabled. Each log records two successful encoder and decoder calls. Only this extension was allowed. These records check integration and do not contribute timings or bit comparisons.

- [RTX 4070 Ti SUPER, cudaMallocAsync](smoke-4070.json)
- [RTX 5060 Ti, native allocator](smoke-5060.json)

See [reproduction instructions](../tools/README.md).
