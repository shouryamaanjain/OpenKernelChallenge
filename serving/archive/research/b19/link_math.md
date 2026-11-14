# b19: link-level lower bounds for SP prefill collectives on 8x H100/H200 HGX (NVLink 4 + NVSwitch 3)

N = 8. GB = 1e9 B. S = full tensor. "out" = GPU->switch (TX), "in" = switch->GPU (RX). Each direction is a separate
450 GB/s budget, so a collective's floor is max(out, in) / B.

## 1. Per-GPU bandwidth
- VERIFIED: "fourth-generation NVLink uses only two high-speed differential pairs in each direction to form a single
  link ... delivering 25 GB/sec effective bandwidth in each direction"; "H100 includes 18 fourth-generation NVLink
  links to provide 900 GB/sec total bandwidth." (https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)
  -> 18 x 25 = **450 GB/s per direction**, and 900 is the two directions added.
- VERIFIED: the H200 SXM page lists "NVIDIA NVLink: 900GB/s" (https://www.nvidia.com/en-us/data-center/h200/). H200 has
  the same NVLink 4 links, so every number here applies to H200.
- VERIFIED: the HGX H100 blog says "eight H100 Tensor Core GPUs and four third-generation NVSwitch", with "multicast and
  NVIDIA SHARP in-network reductions". (developer.nvidia.com/blog/introducing-nvidia-hgx-h100-...)

## 2. Bytes on the wire
- PTX ISA (VERIFIED, https://docs.nvidia.com/cuda/parallel-thread-execution/): multimem.ld_reduce does a "load operation
  on the multimem address a, which involves loading of data from all of the multiple memory locations pointed to by the
  multimem address a" and then reduces them. "Instruction multimem.st performs a store operation of the input operand b
  to all the memory locations pointed to by the multimem address a." These need sm_90 / PTX 8.1.
- NCCL maintainer sjeaugey (VERIFIED, https://github.com/NVIDIA/nccl/issues/1799). The question was whether each GPU gets
  the fully reduced copy (a+b+c+d) straight from the switch, and whether that makes "2(N-1) send/recv for ring
  allreduce and N+1 send/recv for NVLS allreduce". The answer was "Q1: (1) is correct. Q2: it is correct indeed. ... the
  data coming from all GPUs and going back to all GPUs, through the switch, **including from/to the local GPU**."
  - So NVLS ReduceScatter sends S out of each GPU, made of N chunks of S/N with its own chunk included, and brings S/N
    in. NVLS AllGather sends S/N out and brings S in, its own shard included.

## 3. Measured rates
- VERIFIED (https://github.com/NVIDIA/nccl-tests/issues/326): on 8xH100, `all_gather_perf -b 128M -e 16384M -g 8` gives
  busbw of about 360 GB/s. sjeaugey's reply: "360 GB/s is exactly what we'd expect on H100." For a ring, the AG/RS busbw
  equals the per-direction link rate, so the achievable rate is about 80% of 450.
- CLAIMED (a user in https://github.com/NVIDIA/nccl/issues/1281): H100 nccl-tests reduce-scatter busbw 360, all-gather
  350. Sizes are not given.
- VERIFIED number from a user's paste (https://github.com/NVIDIA/nccl/issues/1264): HGX H100 p2pBandwidthLatencyTest
  shows 783.5-783.9 GB/s bidirectional, which is about 392 GB/s per direction (copy engine).
- VERIFIED (TokenWeave, https://arxiv.org/html/2505.11329, Table 1, 8xH100, hidden 8192, bf16): an all-reduce at 16K
  tokens took **986.24 us** and at 32K took 1955.71 us. The 16K case is exactly 256 MiB.
  - INFERRED: that is algbw 272 GB/s, or "busbw" 476. A ring would need 1.75 S / 986 us = 476 GB/s per direction,
    which is more than 450, so this run has to be multicast (NVLS-like).
  - INFERRED: with (N+1)/N traffic it moved 1.125 S per direction, which is **about 306 GB/s per direction** on both
    links at once. The "NVLS AR busbw ~480" figure therefore means about 306-310 GB/s of actual link rate.
- Not found: a primary nccl-tests table of AG/RS at 128-256 MB with NVLS on and off on 8xH100/H200.

## 4. Table (S8 = 268.4 MB, S4 = 134.2 MB)
"Nominal" is 450 GB/s. "Meas." is 360 GB/s for ring and unicast (nccl-tests #326) and 306 GB/s for multicast (inferred
from TokenWeave).

| collective | scheme | out / GPU | in / GPU | min @450 | min @meas. |
|---|---|---|---|---|---|
| AG8192 | (a) NCCL ring | 234.9 MB (7/8 S) | 234.9 MB | 522 us | 652 us |
| AG8192 | (b) NCCL NVLS | 33.6 MB (S/N) | 268.4 MB (S, self-echo) | 597 us | 877 us |
| AG8192 | (c) multimem.st push | 33.6 MB | 268.4 MB (234.9 only if self is excluded) | 597 (522) us | 877 us |
| RS8192 | (a) ring | 234.9 MB | 234.9 MB | 522 us | 652 us |
| RS8192 | (b) NVLS | 268.4 MB (S) | 33.6 MB | 597 us | 877 us |
| RS8192 | (d) ld_reduce pull | 268.4 MB (serves all 8 chunk reads) | 33.6 MB | 597 us | 877 us |
| AG4096 | (a) ring | 117.4 MB | 117.4 MB | 261 us | 326 us |
| AG4096 | (b)/(c) NVLS / mc push | 16.8 MB | 134.2 MB | 298 us | 439 us |
| RS4096 | (a) ring | 117.4 MB | 117.4 MB | 261 us | 326 us |
| RS4096 | (b)/(d) NVLS / pull | 134.2 MB | 16.8 MB | 298 us | 439 us |

Sum of the four, run one after another: ring 1566 us at 450 and 1957 us at 360. Multicast 1790 us at 450.

### Takeaways
1. Run on its own, multicast AG or RS is never a bandwidth win. Its heavy direction carries S, while ring carries
   7/8 S. What multicast saves is SMs and latency: 4-8 SMs in TokenWeave, and "6 SMs or fewer" against 16+ for ring in
   the NCCL 2.27 blog.
2. Multicast loads only one direction: RS fills TX and AG fills RX. Running an RS and an AG at the same time can
   therefore hit the AR floor:
   - INFERRED: RS8192 together with AG8192 is 1.125 S per direction, which is 671 us at 450. Measured equivalent:
     986 us (TokenWeave AR).
   - Run back to back with ring, the same pair takes 1044 us at 450 and 1305 us at 360.
   - Any SP schedule that overlaps one chunk's RS with the next chunk's AG gets this saving.
3. INFERRED and unverified: put each rank in a 7-GPU multicast group that excludes itself, and do the local part with a
   plain local copy or add. That would bring multicast down to 7/8 S on the heavy side. Whether a GPU can issue to a
   multicast object it has not bound memory to is untested.

## 5. Upstream PR #49100 (open; Kimi-K3.1, not Muse)
- Hardware: TP8/DCP8 prefill on **two 4-GPU GB300 nodes** (NVLink 5), chunked prefill 16K.
- It replaces the o_proj and MoE full all-reduces with SP collectives:
  - AG of the normed attention input;
  - RS of the o_proj partial with the residual add fused in;
  - AG of the FFN input;
  - RS of the shared experts in place of their AR;
  - RS of the routed latent sum.
- Implementation: "NVLS pull reduce-scatter and multicast direct all-gather on the TP group's CustomAllReduceV2, in BF16,
  with an NCCL fallback". It adds a 224 MB-per-GPU symmetric buffer at 16K x 7168 and turns on at >= 10240 rows
  (env `SGLANG_K31_PREFILL_SP_TAIL_MIN_TOKENS`).
- The PR reports no per-collective timings. Seconds per 16K request, tail off -> on:
  - 0.677 -> 0.653 (16-66K cached prefix);
  - 0.760 -> 0.713 (147-197K);
  - 1.036 -> 0.949 (410-459K).
- Agentic replay, prompt tok/s per GPU:
  - 69,144 / 67,062 -> 70,040;
  - 69,050 -> 71,881 / 72,446.
  - Run-to-run spread is about 2.5%. These were measured on a day-0 branch, not on main.
- Related, VERIFIED: PR #43296 shows the SM90 world-8 CustomAllReduceV2 table using multicast (MC) for 8-128 MB in graph
  mode and NCCL above that. On H200 TP4, a forced non-multicast 2shot_pull AR of 64 MB took 317.1 us in graph mode.
