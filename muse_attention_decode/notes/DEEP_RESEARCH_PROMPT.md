# Deep research brief: fastest FP8 paged GQA decode / spec-verify attention on NVIDIA H200 (Hopper, sm_90a)

## Who is asking and why
We are competing in a public GPU-kernel competition (Open Kernel Challenge, openkernelchallenge.dev, problem
`muse_attention_decode`). We need techniques, numbers and code pointers that can cut our kernel times by 20-40 %.
Please research deeply, cite every claim (paper + section, blog URL, or GitHub repo + file + line), give concrete
numbers (µs, TB/s, cycles) wherever they exist, and say explicitly when something is your inference rather than sourced.

## The operation (one decode step or one 8-token speculative-verify block)
Per request b and block token j (position p = seq_len_b + j):
- `q, k, v, gate = split(qkv[t])` from a fused bf16 projection output (16 query heads, 2 KV heads, head_dim 64; GQA group 8).
- `q = rmsnorm(q) * 5.473`, `k = rmsnorm(k)`; on sliding-window layers GPT-J-style interleaved RoPE (theta 5e5) on q and k.
- The new k, v are written to a paged FP8 E4M3 KV cache (page size 1 in the scored cases: every token's K row = 2 heads x 64 B
  = one random 128 B row; V likewise in a separate tensor; the page table is a random permutation of a pool sized batch x
  max_len).
- `a = softmax(q K^T / 8) V` over either a 2,048-token sliding window ("sliding" layer) or the whole context ~80,000 tokens
  (+-7.5 % per request, "full" layer). q_len L = 1 (decode) or 8 (verify, causal inside the block).
- `out = rmsnorm(a) * sigmoid(gate)` in bf16.
- Batch sizes 1, 16, 32. Data per request for a full layer: 80K keys x 256 B (K+V) = 20.5 MB; batch 32 = 655 MB.

## How it is timed and scored
- Each shape is captured as a CUDA graph and replayed on an H200 SXM (132 SMs, 1.98 GHz, HBM3e 4.8 TB/s, 50 MB L2);
  every replay starts with a cold L2 (the judge reads a buffer larger than L2 first); a ~4 µs graph fixed cost is subtracted.
- Score = geometric mean over 6 loads (decode/verify x batch 1/16/32) of SGLang-time / our-time, where each load's time is
  46 x (sliding-layer time) + 16 x (full-layer time). So batch-1 shapes are pure latency and weigh as much as the big ones:
  1 µs saved on the batch-1 sliding decode is worth as much as ~25 µs on batch-32 full verify.
- Rules: CUDA-graph capturable; fresh inputs each call (no caching of anything derived from inputs); queries may be rounded to
  FP8 E4M3 (as FA3 does), KV cache stays FP8, BF16 wherever SGLang keeps BF16; every key must be attended (no top-k, sparse or
  block skipping). The baseline is SGLang's FlashAttention-3 path.

## Where we are (H200, µs per shape) vs the baseline
| load | sliding (ours / SGLang) | full (ours / SGLang) |
|---|---|---|
| decode B=1 | 6.0 / 20.7 | 13.6 / 31.9 |
| decode B=16 | 8.4 / 26.5 | 88.1 / 201.0 |
| decode B=32 | 11.4 / 31.5 | 169.7 / 386.5 |
| verify B=1 | 7.9 / 23.3 | 19.5 / 36.6 |
| verify B=16 | 11.8 / 29.6 | 125.3 / 205.5 |
| verify B=32 | 14.2 / 34.5 | 223.8 / 390.7 |
Our geomean speedup is 2.29x; the two leading teams are at 2.91x and 2.90x, so they are ~21 % faster overall than us.

## Our current design (so you can tell what is new to us)
- Split-K over thread-block clusters (up to 16 CTAs, non-portable size), each CTA a contiguous key range; partials (m, l,
  O normalized in f16) pushed to an owner CTA via DSMEM `st.async` + mbarrier complete_tx; cross-cluster merge through global
  memory with an acq_rel atomic "last arriver merges".
- Gathers: `cp.async` 16 B, 8 threads per 128 B row, swizzled smem tiles of 64 keys; page-table entries prefetched by cp.async.
- L=1: `mma.sync` f16 (S^T = K Q^T with 8 heads as the N dimension), FP8->f16 conversion in registers.
- L=8: FP8 `wgmma` (m64n64k32 QK with Q from smem; P in FP8, P.V as m64n72k32 with 8 "ones" rows giving row sums), V^T built
  in smem with ldmatrix.trans + prmt + stmatrix; warp-specialized CTAs (gatherer warpgroup, V-transposer warpgroup,
  2 consumer warpgroups alternating 64-key tiles, setmaxnreg rebalancing); batch-16/32 full verify is MUFU/issue/overlap bound.
- Measured on H100 (local) / H200 (judge): cold DRAM dependent load ~0.35 µs; a 32 KB random gather per CTA lands ~0.9 µs after
  issue regardless of 8-32 KB size; our prologue takes ~1.2-1.5 µs before the first gather is issued (instruction-bound code,
  now being slimmed); the in-cluster DSMEM merge tail costs 1.3-1.6 µs; rarely-executed code (the final cross-cluster merge) costs
  up to ~2 µs extra because instructions are fetched cold from DRAM after the L2 flush; one softmax warp per SMSP reaches only
  ~55 % of MUFU peak; random 128 B gathers reach ~80 % of HBM peak (decode batch-32 full: 3.86 TB/s on H200); our batch-1 sliding
  kernel is ~1.4 µs slower on the H200 than on an H100 while SGLang's is equally fast on both.

## Research questions (answer each with numbers + sources + code pointers)
1. **Latency floor of split-K decode attention.** What end-to-end latencies do FlashDecoding, FlashDecoding++ (asynchronous
   softmax with a unified max), FlashInfer (merge-state, persistent/cascade kernels), TensorRT-LLM XQA (multi-block mode, spec-dec
   path in `cpp/kernels/xqa/mha_sm90.cu`), LeanAttention, POD-Attention, FlashMLA, ThunderKittens decode kernels achieve for
   ~2K-key windows and ~80K-key contexts at batch 1 on H100/H200? How exactly does each do the cross-CTA reduction (separate
   kernel, global semaphores, cooperative grid sync, DSMEM)? Which designs avoid a second reduction pass entirely?
2. **Fast cross-CTA reductions on Hopper.** Measured latencies of DSMEM `st.async` / `red.async` / `ld.shared::cluster`, cluster
   barriers, mbarrier tx completion, TMA multicast; the best pattern for reducing 16 partials of (max, sum, 64-float vector).
   Is a "unified max" (fixed or bounded softmax offset so partials can simply be added, as in FlashDecoding++) safe when q is
   RMS-normalized x 5.47 and k RMS-normalized (|score/8| <= ~44)? What bound/fallback do they use?
3. **Instruction cache on Hopper.** Sizes/levels of the instruction caches (L0, L1/L1.5, constant/instruction shared paths), cold
   instruction-fetch cost after an L2 flush, whether there is instruction prefetching, and documented ways to warm code paths
   (dry-run execution of a function, `__noinline__`, code layout, keeping hot code compact). Cite microbenchmark papers
   ("Dissecting the NVIDIA Hopper architecture through microbenchmarking", Jia et al. Volta/Turing dissections, Citadel reports)
   and any CUTLASS/FlashAttention issue threads about cold-start latency.
4. **Kernel launch and prologue latency.** Cost of kernel-parameter (constant bank) misses, cluster launch overhead, CTA
   rasterization for clusters, programmatic dependent launch inside a single-kernel CUDA graph, minimum time from kernel start
   to first global load; tricks used by low-latency inference kernels (e.g. TensorRT-LLM, FlashInfer, SGLang custom kernels).
5. **H200 vs H100 latency.** Published HBM3e vs HBM3 load-to-use latency (pointer chasing), L2 latency, and random small-access
   efficiency on H200; any explanation for a latency-bound kernel being ~1.4 µs slower on H200 at equal or higher SM clock
   (memory clocks, L2 partitioning, TLB/page size differences, driver settings).
6. **Random-gather bandwidth with page_size = 1.** Best achieved fraction of HBM peak for random 128 B reads on H100/H200; effect
   of sorting page indices, request size (128 B vs 256 B), outstanding requests per SM, cp.async vs LDG.128 vs TMA, L2 sector
   promotion/prefetch hints (`L2::256B`), HBM3e bank/row-buffer behaviour. Any SGLang/vLLM/FlashInfer data for page size 1.
7. **Softmax throughput for FP8 attention on Hopper.** FA3 intra-warpgroup pipelining and ping-pong numbers for head_dim 64;
   FA4's polynomial exp2 emulation (does it pay off on sm_90 or only Blackwell?); computing e4m3(2^x) directly with bit tricks;
   packed f16x2/bf16x2 softmax arithmetic; FP8 wgmma with f16 accumulators (is that considered acceptable precision?); 128-key vs
   64-key tiles; number of consumer warpgroups and register budgets for 64-row (8 tokens x 8 heads) spec-decode tiles.
8. **Spec-verify (q_len 8) full attention at batch 16/32 over ~80K FP8 keys.** Best published µs/TB/s for this shape class
   (FlashInfer small-qo prefill on paged KV, TRT-LLM XQA spec-dec, FlashMLA-style kernels, SGLang FA3 tuned splits), and how they
   overlap gathers with softmax so the kernel stays memory-bound.
9. **Public material about this competition or close analogues.** Blog posts, write-ups, GitHub repos, X/Discord threads on the
   Open Kernel Challenge (openkernelchallenge.dev), "Muse Spark" problems, or GPU MODE leaderboards for decode / paged attention on
   H100/H200 describing techniques of top entries (public material only, no private code).
10. **Cluster scheduling details.** H200 SXM GPC topology (SMs per GPC), max co-resident 16-CTA clusters at 1 and 2 CTAs/SM,
    DSMEM latency vs cluster size, and any pitfalls with non-portable cluster size 16.

## Deliverables
- Per question: the key facts with numbers and sources, plus code snippets or exact file/line pointers.
- A ranked list of the 10 most promising techniques for (a) the batch-1 latency shapes (targets: sliding decode <= 3.5 µs, sliding
  verify <= 4.5 µs, full decode <= 9 µs, full verify <= 11 µs on H200) and (b) batch-16/32 full verify (targets <= 100 / 185 µs),
  each with expected impact, implementation complexity and risks.
- Flag anything that would break the rules (caching across calls, skipping keys, precision below FP8 E4M3 queries / FP8 KV /
  BF16 activations, work outside the timed call).
