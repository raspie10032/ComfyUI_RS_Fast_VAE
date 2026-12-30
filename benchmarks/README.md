# RS Fast VAE 0.1.1 measurements

The [dev42 report](memory42/report.ko.md), [24 node comparisons](memory42/comparison.csv), [8 irregular inputs](memory42/irregular.csv) and [9 process memory samples by call](memory42/vram.csv) document the Qwen Image 2.1 results for this release. The release adds a PyTorch API preflight and updates the version string. The measurements are from dev42. [Verification instructions](../tools/README.md) explain how the original measurements are checked. Earlier snapshots have separate results.

## ComfyUI native node comparison, archived dev38

For dev42 see the [new report](memory42/report.ko.md) and [matched results](memory42/comparison.csv). See also the [previous report](tiles41/report.ko.md). All 326 comparisons below belong to dev38.

[All pairs](all-pairs.csv) · [Overall verdict](overall.json) · [Scorer](../tools/overall_goal.py)

Each pair uses a fresh model, one synthetic input and one standard VAE Encode or VAE Decode via ComfyUI's dispatcher. The harness checks model release. Neither the loader nor the forced unload contributes to the speedup. The measured node interval includes dispatch, transfers, cleanup and GPU synchronization. Memory is PyTorch peak allocated MiB during loading and execution. It excludes reservations and other processes. The stock reference records were retained, with checks for matching inputs, runtime, implementation and weights. Each pair is one observation, with potential variability from load, clocks, library initialization and file caching. A new model does not imply a fresh process. See the first_in_process column.

A pass requires actual optimized work, the same output shape and dtype, identical hashes of the final tensor bytes and an unrounded stock time at least twice the accelerated time. A native fallback always fails the speed goal. The observed minimum includes all runs. Optimized extrema alone exclude native-only and mismatched outputs. The scorer never awards points for an estimated gain or for saving loader time.

| Suite | Pairs | Scope |
|---|---:|---|
| [Native](queue.csv) | 152 | Wan 2.1 and Anima Qwen Image on two GPUs, including 40 concurrent-load cases |
| [Sizes](sizes/pairs.csv) | 112 | Mixed models, unusual dimensions, native cropping and large images |
| [Operators](portable/pairs.csv) | 30 | Alternative VAE structures and CPU |
| [Qwen Image 2.1](portable/qwen21/pairs.csv) | 24 | Separate RGB and RGBA inputs, RGBA decode, two GPUs |
| [No optional kernels](portable/no-kernels/pairs.csv) | 6 | Portable mode |
| [Chunked](portable/chunked/pairs.csv) | 2 | Portable mode with host-managed I/O |

Wan 8×8 encode raised an error in native attention on both devices, so it has no speed ratio. The corresponding decode is outside the matrix. Additional providers, weights and inputs remain unverified. Localhost smoke tests check integration separately and do not contribute speed scores.

## Local development snapshot

The measured auto path passed 140 of 318 calls. A further eight portable diagnostics had zero passes. Across both groups, the 326 returned tensors matched stock. Eleven native calls were counted as misses. Thirty-one observations were slower than stock. The six families of weights are not six independent implementations. The specialized Wan route contributed 139 of the 140 passes. No Qwen Image 2.1 case passed. The original 152-case block dropped from 138 passes on 0.1.0 to 86 in this snapshot. The builds ran at different times. The comparison does not isolate the cause of the regression.

[Debug path receipt](debug-paths.json) lists the four binaries whose non-executable line tables were sanitized after measurement. Recorded measurements retain their source hashes. The scorer pins the exact receipt and checks the correspondence to the packaged hashes. An independent [smoke test](../tools/smoke_debug.py) checked these four packaged projections against PyTorch on the two GPUs. The [results](debug-smoke.json) are excluded from the 326 node comparisons.
