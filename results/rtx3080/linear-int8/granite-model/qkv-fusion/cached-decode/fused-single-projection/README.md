# Single-row quantization fusion on RTX 3080

Both modes use the same Granite checkpoint, packed INT8 QKV weights, SmoothQuant factors and dynamic KV cache. The baseline quantizes each activation row into a temporary INT8 buffer, then consumes that buffer in a Tensor Core linear. The fused path computes the same row quantization inside each output tile, uses an INT32 dot reduction and writes BF16 directly. Prefill and other multi-row activations retain the existing implementation. Granite uses four output channels per tile for both projection widths in this experiment.

For a 512-token prompt, the timing excludes token selection and measures a block of 16 forced decode tokens with synchronized wall time. Each mode has 12 blocks from three held-out prompts and two processes, with the mode order reversed in the second process.

| Mode | Decode ms/token | Decode peak MiB |
|---|---:|---:|
| Separate activation quantization and INT8 linear | 51.56 | 2510.46 |
| Fused single-row projection | 48.49 | 2510.46 |

The reduction is 5.95% in this comparison. All four runs have the same SHA-256 hashes of BF16 logits at prefill and each of the 16 forced steps, 51 positions per run. The standalone `micro` runs check output bits against the separate implementation, covering odd dimensions, zeros, ties, channel rescaling and the selected widths. They time individual Graph replay projections. Lane-tile rankings were sensitive to run conditions. The model result pertains to the four-output tile, selected from an initial pilot.

Nsight Systems captures 16 decode steps after one 512-token prefix. The baseline runs 768 quantization and 768 linear kernels. The fused path runs 768 single-row projection kernels. The per-call peak PyTorch allocation is unchanged at the reported precision.

Use `python -m torch_gpu_optimization.granite.benchmarks.granite_qkv_decode_bench --mode fused --layouts dynamic --prefixes 512 --check-steps 16` with the same pinned Granite model and WikiText corpus. Add `--fuse-projection` to select the experimental mode.
