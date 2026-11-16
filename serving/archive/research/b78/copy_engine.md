# Batch 78 job B: peer-to-peer copy-engine pulls on H100 / H200 NVSwitch nodes

**Sources:** a helper's web read, generic queries only. Pages and extracts are in `research/b78/web/`.
**Labels:** M = measured in the source; I = inferred here. **No source measures 32 / 64 MiB peer copies on H200**:
every per-size number below is HGX H100. H200 has the same NVLink 4 (450 GB/s per direction), so the H100 figures
should carry over (I).

## 1. One copy, by size (H100)

**ParallelKittens (arXiv 2511.13940v1, HGX H100 8x80GB SXM):**
- **Table 1** (1 GB moved, M):

  | Method | H100 | B200 |
  |---|---|---|
  | Copy engine | 368.82 GB/s (82% of 450) | 726.13 (81% of 900) |
  | TMA | 350.01 (78%) | 669.12 (74%) |
  | Register | 342.68 (76%) | 628.35 (70%) |

- §3.1.2: "To sustain over 80% bandwidth utilization, the transfer granularity must be at least 256 MB when using the
  copy engine, whereas device-side methods achieve comparable utilization with only 2 KB."
- **Figure 2** (1 GB moved in messages of each size; copy-engine curve digitized from the PDF's vector data:
  `web/pk/fig2_digitized.txt`):

  | Message | GB/s | % of 450 | Per message |
  |---|---|---|---|
  | 1 MiB | 190 | 42% | 5.5 us |
  | 4 MiB | 299 | 66% | 14 us |
  | 8 MiB | 326 | 73% | 26 us |
  | 16 MiB | 343 | 76% | 49 us |
  | **32 MiB** | **355** | **79%** | **95 us** |
  | **64 MiB** | **363** | **81%** | **185 us** |
  | 128 MiB | 367 | 82% | 366 us |
  | 256 MiB - 1 GiB | 369-370 | 82% | |

- Fit above 8 MiB: **t ≈ 4 us + size / 371 GB/s** (I). So the paper's "≥ 256 MB" is conservative: 64 MiB already
  gives ~98% of the 1 GB rate.
- Figure 3, H100 panel, read by eye: TMA reaches ~320 GB/s with ~10 SMs; register copies ~335 GB/s at ~35 SMs.

**busGrind on HGX H100** (driver 530, CUDA 12.1, M; define-technology.com/hgx-8x-h100-nvlink-benchmarks/):
- P2P unidirectional ~350-358 GB/s (one row ~300); bidirectional 695-714.
- deviceQuery: "Concurrent copy and kernel execution: Yes with 3 copy engine(s)".

## 2. Seven 32 / 64 MiB pulls one after another, all 8 GPUs at once

- **One idle pair:** 7 x 32 MiB ≈ 0.63-0.66 ms; 7 x 64 MiB ≈ 1.27-1.3 ms (I, from Figure 2).
- **All 8 GPUs, staggered order** (rank r pulls (r + s) mod 8 at step s; each step a permutation):
  - busGrind measured this shape: concurrent pairs L2R 372-377 / R2L 283-291 GB/s; a concurrent ring L2R 371-377 /
    R2L 280-316 (M; the direction labels are undocumented).
  - **Expected ~280-375 GB/s per GPU: 7 x 32 MiB in ~0.63-0.85 ms, 7 x 64 MiB in ~1.3-1.7 ms** (I).
  - For comparison, the NCCL all-gather of 256 MiB at ~350 GB/s busbw is ~0.67-0.75 ms (intel batch 19). So the pull
    is not faster than NCCL. Its only gains are that it runs beside the GEMMs and takes no SMs.
- **All ranks pulling in the same order:** 7 receivers share one source per step, ~4.4 ms (I), about 7x worse.
  - TRT-LLM DWDP (tech blog 19, GB200) names this "many-to-one contention at the source-side copy engine"; round-robin
    slicing gave +8% TPS / GPU (M).
  - DWDP's code interleaves 2 MiB slices across peers in one `cudaMemcpyBatchAsync`
    (`tensorrt_llm/_torch/modules/dwdp/weight_manager.py`, `MEMCPY_BATCH_SLICE_BYTES = 1 << 21`). The paper (arXiv
    2604.01621) used 1 MB.
- **PyTorch's `fused_all_gather_matmul` uses exactly the staggered pattern:** serial pulls with
  `src_rank = (rank + step) % world_size` on one backend stream at priority -1, with the matmul on the main stream
  (`torch/distributed/_symmetric_memory/__init__.py`, ~lines 1073-1083).

## 3. Several copies in flight against one after another

**Evidence: no gain, possibly a loss.**
- **One pipe:** NVIDIA forum thread 204705 (2022, GPU not stated). Rank 0 ran `cudaMemcpyAsync` from 7 IPC peers on
  7 streams, and Nsight showed them serialized. NVIDIA's reply: "There is only one pipe/connection to that GPU".
- **Copy engines by direction:** thread 365145 (2026, H100 / H20): "by default the CUDA driver assigns copy engines to
  different directions (H2D, D2H, and P2P)".
  - H100 / H200 have 8 physical copy engines (MIG docs: 7g.80gb / 7g.141gb list 8 CEs).
  - CUDA reports `asyncEngineCount` = 3.
- **Ingress cap:** 450 GB/s nominal per direction, and one 32-64 MiB copy already reaches 79-81%. At most ~10% is
  left (I).
- **Everyone at once is slower:** busGrind's "all to all across all devices running concurrently" measured
  193-277 GB/s per GPU (gather) and 196-230 (scatter) on HGX H100, against ~350 for pairs (M).
- **Trap:** `CUDA_DEVICE_MAX_CONNECTIONS=1` also limits copy connections to 1, so all copy streams share one queue.
  `CUDA_DEVICE_MAX_COPY_CONNECTIONS` overrides it (CC ≥ 8.0, default 8; CUDA Programming Guide §5.2.3).
  - SGLang sets `CUDA_DEVICE_MAX_CONNECTIONS=8` at launch (`wt-ce/.../entrypoints/engine.py:1921`), so not affected.

**For CE2's `--layernorm-sp-pull-gather N`, use N = 1 (I).**
- k in flight makes each rank read k peers at once and each peer serve k readers: the all-to-all shape measured slower
  per GPU.
- The first block also lands after ~k copy-times instead of one, which delays the first overlapped GEMM.
- The load-time line (1 / 2 / 7) will show it directly.

## 4. SMs and interference

**No SMs for peer copies:**
- ParallelKittens: the copy engine "has the advantage of not occupying SM resources".
- PyTorch async-TP: the transfer "does not require any SMs".
- DWDP: `cudaMemcpyAsync` "does not consume SM resources".

**Exception, same-device copies:** "Copy engines are not designed to scale to device memory bandwidth so kernels are
used for D2D" (forum thread 365145). This matches our H100 measurement of a same-device copy as an SM kernel (lending
notes).
- A copy whose source is a peer IPC mapping is a P2P copy for the driver, even though torch wraps the mapping as a
  local-device tensor (I; the published pulls use the same call).
- To confirm on a node, Nsight should show "Memcpy PtoP", not a kernel or DtoH + HtoD.

**Interference:**
- **Shared HBM bandwidth.** PyTorch async-TP notes copy-engine transfers "still share the same memory bandwidth".
- **DWDP on GB200** (arXiv 2604.01621 App. A, M):
  - dense GEMM +6.6% beside the pulls (177.50 -> 189.28 us);
  - attention ×1.19;
  - memory-bound "others" +17.6%;
  - grouped GEMM unchanged;
  - short overlaps (Table 7): kernel time ×1.226 at GPU clock ×0.798, blamed on "power-induced frequency throttling
    rather than L2, DRAM, or NVLink contention".
- **H100, positive:** PyTorch Conference EU 2026 slides p.22 (M). An FSDP copy-engine all-gather overlapped with an
  8,192^3 matmul on 8x H100 went 2.02 -> 1.77 ms (-14%).
- **Caveat** (ParallelKittens): copy-engine all-gather + GEMM designs (Flux, CUTLASS, Triton-Distributed) are "slower
  than the non-overlapped baseline on smaller matrix sizes".
- **Host offload (forum thread 372474):** background D2H copies cut all-pairs peer bandwidth on 4x V100 (~181 -> ~128
  GB/s), and an NCCL slowdown on H200 under D2H traffic is reported. This matters if host-tier KV write-through runs
  during the pulls.
- **Our cap (I):** with 8 GPUs pulling and serving ~0.37 TB/s each way, that is ~22% of H100 HBM (~15% of H200).
  Under the 700 W cap budget a +5..+20% slowdown of the overlapped GEMM. Our stage replica lost ~10% of clock to DRAM
  traffic (M, `rig/stage_b`).

## 5. First use and stalls

- **IPC setup** (Hazy Research PGL post, B200): "a few milliseconds for virtual address export and import", and "up to
  hundreds of milliseconds for OS IPC overhead". Do it at load: CE2 does.
- **`cudaIpcOpenMemHandle`** requires `cudaIpcMemLazyEnablePeerAccess`, which enables peer access. Our IPC manager
  passes it. A repeated open in one context only increments a reference count (driver API docs).
- **Without P2P access**, copies are staged through the host, with 100-200 us of host overhead per copy above 5 MB
  (forum 268437). That would show as DtoH + HtoD pairs.
- **First-copy TLB / mapping stall:** nothing published. nvbandwidth keeps the TLB warm by design. CE2's load-time
  first call per form is the warm-up.

## 6. Blackwell only (do not mix)

- B200 copy engine 726 GB/s (81%). The Hazy blog's register figure differs from the paper (541 vs 628 GB/s).
- NCCL 2.28 "Umbriel" copy-engine multicast all-gather: ~780 GB/s against ~620 GB/s on SMs, ×1.25 at 4 GB.
  - NCCL 2.28.3 copy-engine collectives cover AlltoAll / Gather / Scatter.
  - They need symmetric windows and `NCCL_CTA_POLICY_ZERO`.
  - No Hopper figures or minimum sizes are published.
- All DWDP figures are GB200.

## What it means for the pulled qkv gather

| Question | Answer |
|---|---|
| 32 MiB / 64 MiB single copy | ~355 / ~363 GB/s (H100, M) |
| 7 serial pulls, staggered, all GPUs | ~0.63-0.85 ms for 7 x 32 MiB, against NCCL's ~0.67-0.75 ms for the 256 MiB all-gather |
| 7 streams at once | no faster; all-to-all shape measured 193-277 GB/s per GPU. **Ship N = 1** |
| SMs | none for peer copies (published, several sources); same-device copies are kernels |
| Interference | HBM and power: budget +5..+20% on the overlapped GEMM |
| First use | IPC setup at load (done); no known first-copy stall beyond that |

**Net:** the transfer itself is not faster than NCCL. The gain is the overlap with the qkv GEMMs, minus the power-cap
slowdown of those GEMMs. The NEW-1 hypothesis (attention-input stage 1.62 -> 0.95-1.3 ms per layer) is therefore
plausible at its upper end, ~1.1-1.3 ms (I).
