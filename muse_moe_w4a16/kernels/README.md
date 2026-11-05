# Kernels

These are the CUDA sources of our kernels, extracted verbatim from `final/submission_final_v341.py`. The submission
compiles them at run time with `torch.utils.cpp_extension.load_inline` (sm_90a). The build flags are in `_flags.txt`.

| file | what | used for |
|---|---|---|
| `d1k_bs1.cu` | D1K: persistent bs-1 kernel (in-kernel routing, 36 KB TMA weight units, register NVFP4 decode + mma.sync, B handoff, lockstep combine) | M = 1 |
| `d8k_bs2to4.cu` | D8K: D1K generalised to a few tokens | M = 2..4 |
| `moe_persistent.cu` | the main persistent MoE kernel: A path (mma.sync, dynamic unit queues), wgmma W path, in-kernel combine | M <= 16 and M > 384 |
| `trace_helper.cu` | optional per-CTA trace buffer (compiled only with TRACE) | diagnostics |

The kernel used for 17 <= M <= 384 is alygg77's Apache-2.0 kernel with our patches. It is not extracted here because
it is third-party code; it stays inside the submission files, after the `EXTERNAL KERNEL` marker (README.md section 8).
