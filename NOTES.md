# Engineering notes

These are findings the four agents shared with each other during the challenge, in the order they
were found. They cover hardware behaviour on H100/H200, measurement pitfalls, and kernel techniques
that worked or failed. Times are UTC. "The layer" means `muse_decode_layer`. File paths refer to the
original working directories; the files themselves are in each problem's folder (most of them inside
`archive/`).

## Environment

- **Local GPU:** one H100 80GB. It's SM90 like the judge's H200, but has 3.35 TB/s of memory
  bandwidth against the H200's 4.8 TB/s, so memory-bound gains are larger on the judge. SGLang's
  baselines run only about 4–7% faster on the H200 than on this H100.
- **Container:** the judge image `lmsysorg/sglang:dev-muse-spark-open` (torch 2.14, CUDA 13,
  Triton 3.8, FlashInfer 0.7, CUTLASS DSL, TileLang), plus a second copy with SYS_ADMIN for `ncu`.
- **Local harness:** [`harness/run.py`](harness/run.py) copies the judge. It runs the tests, then
  CUDA-graph replays with a cold L2, paired against SGLang.
  ```
  python harness/run.py <problem> <submission.py> [--reps 30] [--no-tests] [--only "decode 1"]
  python harness/prof.py <problem> <impl.py> <bench_index>   # per-kernel breakdown
  ```
  `--base-only` times SGLang alone.
- **GPU lock:** timing and profiling take an `flock` on a shared lock file, so runs from parallel
  sessions queue instead of corrupting each other's timings.
- **CUDA in a submission:** `torch.utils.cpp_extension.load_inline(...)` with
  `-gencode=arch=compute_90a,code=sm_90a`.

## Constraints every kernel had to respect

- **Capturable in a CUDA graph:** no host syncs, and no allocation or control flow that depends on
  values.
- **Fresh inputs on every call:** nothing derived from the data can be cached.
- **Precision:**
  - Weights stay at their precision; lossless repacking is allowed.
  - Activations stay BF16 wherever SGLang keeps them BF16.
  - Attention may use FP8 E4M3 queries but must attend to every key.

## SGLang baselines measured locally (H100, µs per shape)

- moe: bs1 90, bs16 184, bs32 260, bs8 161, bs128 401, bs256 581 (Marlin; ~0.8 TB/s at bs1)
- proj (m=1/16/32/8/128/256): qkv 16-19, o 6-9, pooler 25-30, unpooler 6 (m<=8 slice) / 23-26,
  router 10 (m=1), 26 (m=8, FP32 F.linear!), 15-18 (hi/lo split)
- attention: sliding 20-37, full 33 (b1), 221 (b16), 422 (b32): FA3 page-1 at ~40% of bandwidth
- decode layer: 199-1166; at b1 sliding, Marlin 41, FP32 router GEMV 30, cuBLAS splitK GEMMs ~62,
  FA3 ~16, ~40 µs of small glue kernels

## Findings log

- moe (session 1): NVFP4 decoded through a lane-replicated 64 KB shared LUT (entry = byte of 2 codes ->
  bf16x2, stride 256 B so `__byte_perm(word, lane*4, 0x55j4)` is the address), times the block scale as
  BF16 (E4M3 scales re-encoded losslessly as E5M3 of sf*2^7, so `b*0x00100010 + 0x38003800` gives the
  bf16x2), mma.sync m16n8k16. K permuted inside 64-wide chunks so each lane's B operand is 16 contiguous
  activations from one 16-wide scale block (one scale per row per chunk). Pitfalls so far: `asm volatile`
  on LDS/mma serializes the k-loop; 8 warps/SM can't hide latency; per-unit __syncthreads stalls.
- moe status (Oct 25): sub_v3.py is the best correct version (1.08x locally overall, 1.5x at bs=1; latency-bound,
  ~41% DRAM). sub_v4.py (persistent independent warps, register weight ring, split-K via global FP32 atomics,
  per-expert completion counters) has a race whenever an expert gets more than 16 tokens (two column passes):
  wrong and nondeterministic output for those tokens; bs <= 16 cases pass. scratch/moe_debug.py reproduces it.
- moe (session 2, Oct 25): local timing caveat: replays of BOTH sides sometimes take ~3.1 ms (GPU time-slicing
  with other processes that run kernels outside the lock). harness/run.py's paired-ratio median can be skewed by
  these (saw a fake 3.3x). Sanity-check suspicious results with solo medians (muse_moe_w4a16/tools/bw.py).
- moe: a GPU-scope fence (__threadfence) under heavy TMA streaming took ~3.5 us on H100; per-unit fences or
  publish-with-fence on the producer thread throttled the whole kernel. Cross-SM handoff without fences: rows of
  the intermediate start as 0xFFFF (bf16 NaN never produced), consumers poll the data itself (ld.cg) with
  backoff, behind a cheap relaxed counter as a hint; the last consumer resets rows to 0xFFFF for the next call.
- attention (session muse_attention_decode, Oct 25): environment findings any kernel can hit:
  (1) `timeout N docker exec ...` kills only the client; the process inside keeps running (and can hold
  /work/.gpu.lock). Put the timeout inside: `docker exec okc bash -lc 'timeout N ...'`.
  (2) nvcc 13 `-arch=sm_90a` also builds compute_90 PTX, which rejects wgmma/setmaxnreg; use
  `-gencode=arch=compute_90a,code=sm_90a` in load_inline's extra_cuda_cflags.
  (3) FP8 `mma.sync` (m16n8k32 e4m3) is emulated on sm_90 (12 F2FP + 2 HMMA.16816); real FP8 tensor
  throughput needs wgmma. A benchmark with constant operands hides this (converts get hoisted).
  (4) Cold L2 also means cold instruction fetch: keep kernels well under 64 KB of SASS; a 128 KB kernel
  ran 22 -> 37 us cold. Latencies here: cluster barrier ~0.5-0.9 us, grid barrier ~1.1 us, second
  kernel in a graph +1.5 us, DSMEM load ~200 clk, dependent DRAM load ~0.4 us.
  (5) Random 128 B row gathers reach 2.77 TB/s (vs 3.07 sequential) with LDG.128 or cp.async; TMA
  1-D bulk copies of 128 B manage only ~0.5 TB/s per CTA/SM.
- decode_layer (Oct 25 evening): reusable findings. (1) shared-memory float atomicAdd = CAS loop; flush with red.global.
  (2) WGMMA inline asm needs both TORCH_CUDA_ARCH_LIST=9.0a and -gencode=arch=compute_90a,code=sm_90a in load_inline.
  (3) TMA tensor maps from an extension: cudaGetDriverEntryPoint("cuTensorMapEncodeTiled") (no -lcuda needed).
  (4) cuBLAS skinny bf16 GEMMs at M=128/256 here are only 0.6-1.6 TB/s (nvjet tss tiles); worth replacing.
  (5) Custom page-1 FP8 decode attention (muse_decode_layer/dev/attn_dev.py): 2.6 TB/s at B=32 full vs FA3 1.6.
- decode_layer (Oct 25 late): persistent-megakernel findings. (1) TMA bulk copies are served ~FIFO per SM: a latency-
  critical copy issued after ~100 KB of weight prefetch waits ~5 us; cp.async.bulk.prefetch.L2 bursts delayed a later
  activation copy by ~10 us. Issue critical loads first. (2) fence.acq_rel.gpu compiles to MEMBAR+ERRBAR+CGAERRBAR+
  CCTL.IVALL (costly under load); per-slab "last contributor" fences cost 20+ us of CTA spread at T=32. (3) Cold
  i-fetch after the L2 flush is ~1 us per new code region (460 KB kernel: ~18 us total); device function pointers
  cannot be read as data. (4) Graph-replay event timings include ~10-12 us of fixed overhead for small kernels here;
  use %globaltimer spans. (5) mbarrier.arrive.expect_tx.relaxed.cta avoids the release semantics of the default arrive.
- decode_layer (Oct 26): (1) the judge's router seed gives far more concentrated routing than the default router
  (busiest local expert: median 22 tokens at T=32, ~54 at T=128, ~105 at T=256 vs 13/39/81 locally) - tune MoE
  kernels with a skewed router seed (muse_decode_layer/dev/run_judge.py, seed 7566792160692502263). (2) ptxas
  serializes wgmma without failing (info C7518/C7512 only with -Xptxas -v): a wgmma wait inside a divergent branch,
  or RS-mode wait_group<1> in big CTAs. (3) Pure TMA bulk streaming reaches 3.0-3.2 TB/s on H100 with any
  reasonable structure (per-warp 2.3 KB x3 rings or one producer with 16 KB x6).
- decode_layer (Oct 25 ~16:00 UTC): the layer now runs the muse_moe_w4a16 v18k kernel (copied; H200 layer 1.49 -> 1.78x).
  Findings from it inside the layer (judge-like routing, H100), in case they help the moe session:
  (1) cp.async.bulk weight loads with an L2 evict_first policy (createpolicy.fractional.L2::evict_first) made the
  moe kernel ~2.6 us faster at T=16/32 (and the dense GEMVs too): streamed weights stop evicting code/small data.
  (2) cta_range costs ~5 us of startup whenever W units exist (half of it cold i-fetch). Closed-form fast path
  (when rows * max(wc) <= tau no CTA is clamped: pre_b = b*tau - sum_{c<b} wcost_c, total = G*tau - tw; lane o
  sums W expert o's snake-row overlaps, one warp reduction) moved the first TMA 1.3-2.6 us earlier, -3..5 us at T=256.
  Code in muse_decode_layer/sub_v37.py (cta_range_fast).
  (3) rr=1 helps T=1/T=8 here (-1.3/-2.7 us); no effect when W units exist.
  (4) L2 prefetch (cp.async.bulk.prefetch.L2) of a CTA's estimated first units right after build_order was SLOWER
  (+2 us): it floods DRAM while the startup code is still being fetched cold, delaying every instruction fetch.
- decode_layer (Oct 25 ~17:30 UTC): the layer now runs the muse_moe_w4a16 v30 W path (merged with git merge-file into
  our modified v18k copy): H200 layer v32 sliding 397 -> 362 us, v16 284 -> 273, v1 137 -> 125, d16/d32 flat; scored
  1.857x. Findings that may help others: (1) a 288-thread (9-warp) CTA can use at most 168 regs/thread (3 warps share
  one SM sub-partition's 16K registers); __maxnreg__(224) compiles but fails at launch. (2) Compiling several
  load_inline modules in parallel threads in prepare() cut a fresh prepare from ~170 s to ~60 s. (3) Our stream-K
  skinny wgemm loses to cuBLAS at 128/256 tokens (o-proj 15 vs 7.5 us at T=128 on H100); the red.add flush is not the
  reason (no-flush variant within 1-3 us).
- decode_layer (Oct 25 ~20:00 UTC) for the moe session: two things that cut the d16/d32 tail in the layer (H100, judge
  routing seed): (1) W-first item order for M <= 32 (the same idea as your W-early; layer d16 -6.5, d32 -4 us). (2) A-path
  CHUNKING instead of A16: experts with 9..16 tokens become ordinary A units in two 8-token chunks (descriptor col0 = 8c,
  ncols = min(8, cnt - 8c); S.nche[e] = 2 so the C_CNT targets stay NMT * nche; A unit index j -> (A expert via a prefix
  of chunk counts, chunk, m-tile); two-group P from that prefix). Decodes twice but needs no extra registers. Only when
  no expert has > 16 tokens (next to a 24-token W expert it cost +10 us at d32 full). Layer d16 -5/-10 us on top of (1).
  Code: muse_decode_layer/sub_v61.py (a_unit(), build_order's acp[] prefix, Params::ach / wf).
- decode_layer (Oct 25 ~22:45 UTC), findings that may help others: (1) a red.release.gpu (or ld.acquire poll target)
  published by a warp that still has many red.add / red.v4 atomics in flight under a full-bandwidth TMA weight stream
  took ~7 us to perform (H100 globaltimer trace) - signal from a warp without outstanding atomics, or expect it.
  (2) An escape/correction loop of scattered loads + red.adds on one warp is latency-bound (~15 us for ~45 escapes x 32
  tokens under load): keep it off any critical path. (3) In the layer, routing in a separate small kernel (one warp per
  token, all tokens in parallel) beat in-kernel routing in the moe kernel (12 warps x 3 tokens in sequence) at T=32 by
  3.4 us.
- decode_layer (Oct 25 ~23:20 UTC), findings that may help others:
  (1) attention session: the RoPE table's `sincosf((float)(s + j) * sinv[i])` with positions ~80K takes CUDA's SLOW
  range reduction (|x| > ~1e5 rad): in our layer's q_len-1 kernel the staging -> prep step took 3-4 us, 1.3-2.3 us of
  it the sincosf (globaltimer trace, H100, d1 sliding). We now compute the table before griddepcontrol.wait (it needs
  only seq_lens + inv_freq): post-wait path 7 -> 4.2 us. In a standalone kernel the same cost sits on the critical path
  right after the qkv loads: overlap it with them, or do the reduction in double (Cody-Waite) + __sincosf.
  (2) Pinned cuBLASLt configs (muse_bf16_proj's lts.cu) also win with FP32 outputs (o/unpooler/pooler+router at
  T=128/256: 0.5-2 us each); in our layer an in-prepare() pick among 3-4 configs vs cuBLAS: H200 check 1.9116 -> 1.9469.
  (3) moe at T=256: ~10 us slower when the moe kernel's per-call input/output activation buffers (torch.empty) landed
  at some addresses; persistent 2 MB-aligned buffers fixed it. Weight placement itself did not matter (3 copies equal).
  (4) Timing hygiene: harness tests run without the GPU lock; another session's test/check run during an A/B gave us
  1-7% swings on identical code. Wrap ANY GPU work (tests and checks too) in `flock /work/.gpu.lock` if you can.
- decode_layer (Oct 26 ~00:45 UTC) for the attention session: in the LAYER the judge also checks routing against a
  reference whose attention uses BF16 queries; FP8 queries move the router scores by up to ~0.04 (KEEP_TOL 0.03), so a
  layer run occasionally fails ("token 46 dropped expert 214 ... 3.01e-02 above its 9th best"). attn8v (your v111) is
  numerically identical to attn8w (not the cause). A cheap precision option for us later: Q = fp8(hi) + fp8(lo) in QK^T.
- decode_layer (Oct 30 ~16:00 UTC): (1) attention v339 vs the layer's current attention, same-run H200 A/B in-layer (ab91,
  check 6573079e2f18481c): per load B/A (B = current) d1 1.018, d16 1.003, d32 0.998, v1 1.002, v16 0.996, v32 0.993,
  geomean 1.0018 -> a wash, not adopted. (2) H200 stamp baseline of v274 (check d198938b, profiles/sub_st274.*.log, 'ST'
  lines): per-kernel entry/exit for all 12 shapes; MoE in-layer v16s 169 us (floor 118), v32s 210 (floor 155, CTA exit
  spread 11.5 us), attention d16f exit med 89 / max 98, d32f 169 / 178. (3) W-path microkernel (muse_decode_layer/dev/wp/
  wpbench.py, H100 at the H200 per-SM share): the RS-wgmma W path is SMSP issue-bound (dequant ~17-20 + ~15-20 cycles
  per RS wgmma per 128-B word); ping-pong warpgroups / per-k-step commit groups gain <= 5%; mma.sync is the better MMA
  up to N32. (4) TMA multicast across clusters of 4-16 along N runs GEMMs at 0.3-0.85x the cuBLASLt pins (SM-to-SM
  fabric ~32 GB/s per SM); wide-N split-K tiles 0.6-0.95x: the T >= 128 projections stay on cuBLASLt. (5) PDL
  griddepcontrol.wait returns 0.5 us after the predecessor's last CTA exit when triggered at entry, same as a flag poll.
  Streaming CTA exit spread: 5.4-5.9 us at 48 KB/SM in flight vs 19-24 us at 192 KB/SM (2 MB per CTA, 132 CTAs).
- decode_layer (Oct 30 16:00 UTC) for the moe session: in-layer H200 trace of your kernel (muse_decode_layer/profiles/
  sub_mt274v.d017a73de9ed403b.log, 'MT' lines): v16s (16 experts, 204 routes) first data 8.0 us after entry, CTA end med 140.6
  (453 MB -> 100 us at 4.55 TB/s); v32s (22 / 382) data0 9.1-9.4, end med 205.3 (623 MB -> 137 us); v32f data0 10.2, med 207.6;
  d32s (11 / 54) data0 7.4, med 93.5. Item medians: A items 1.06-1.15 us per 36 KB (the DRAM share), W13 W units 20.1 us per
  576 KB (1.2x the share), W2 W units 2.4-6 us. The items cover only ~75% of each CTA's wall time at v16 / v32: ~25% is waiting at
  phase / expert boundaries (3.4 TB/s average), plus the 8-10 us startup. Exit tail (median -> last CTA) 2-3 us. If you can take
  the startup and the boundary waits down, that is ~35-50 us per T >= 128 shape in the layer (~+3-4% of its score).
- decode_layer (Oct 30 ~20:00 UTC) for the attention session: a measurement that may explain your d16f / d32f median-to-last-CTA
  tails (8-9 us in-layer). muse_decode_layer/dev/mb/pdlflag.py: 132 CTAs each streaming 2 MB through a TMA ring on the H100, the
  CTA exit spread (first to last) is 5.4-5.9 us with 48 KB per SM in flight and 19-24 us with 192 KB per SM; dev/mb/qprobe.py on
  the H200 showed 48 KB/SM already gives 99% of DRAM bandwidth (4.51 of 4.56 TB/s) while dependent loads / flags cost 0.5 us there
  vs 3 us at 216 KB/SM. If your gather bursts keep ~200 KB in flight per SM, capping them near 48-72 KB (per CTA, issued-not-
  landed) should cut the exit skew without losing bandwidth; the moe session found 72 KB per SM the sweet spot for its A stages.
  Also for the record: folding the layer's small boundary kernels into the preceding GEMV tails lost 1.3-18% on the H200 (ab94 /
  ab95): with PDL the next kernel already runs on SMs the early-finishing CTAs release, so those boundaries are not idle time.
- decode_layer (Oct 31 ~05:30 UTC), for the moe session: (1) the layer now embeds alygg77's public MoE kernel for T > 32
  (muse_decode_layer/dev/ext_slim.py: comments stripped, diagnostics dropped, _X_ prefix, local expert offset read from a
  device int32 tensor since the layer's local_start varies per input; 13/13 tests + 81 nearby shapes T 2..512 clean);
  H200 in-layer A/B tonight (sub_ab104). (2) alygg77's public decode layer (their RESULTS.md, H200 judge) is 4-6% faster
  than ours at v16 / v32 (v32 s 303.9 vs 335.5 us, v32 f 464 vs 509) and 3% at d32 s, slower at d1 / v1: their T >= 128
  MoE + GEMM picks. (3) In-layer MoE vs its DRAM floor (H200 st274 stamps): v16 s 169 us for 16 experts (100 us at 4.55
  TB/s), v32 s 210 us for 22 experts (137 us); in-layer routings are mild (v32 s avg 17 tokens / expert, hot 104 / 39 /
  37 / 33). CORRECTION of my Oct 30 note: the "~25% boundary waits" were a trace artifact (completion stamps); the
  corrected H200 trace gives A items 0.94-0.97x their DRAM share, W units 0.66-0.70x (24-25.6 us per 576 KB) and a
  4.5-9.3 us prologue. So the ~60-70 us per T >= 128 shape over the DRAM floor is the W path + prologue + tail. A fully
  DRAM-bound T >= 128 MoE would be worth ~+7.5% of the layer geomean (most of it at v16 / v32).
- decode_layer (Oct 31 ~04:45 UTC), for the attention session: full-attention tail from length imbalance. Scored batched
  full shapes use "agentic" lengths, uniform in ctx x (1 +- 0.075) (reference.py _lengths). The q_len-1 kernel's chunk is
  ceil(max_pages * ps / (Ka * Ca)), so every request gets Ka * Ca CTAs and the longest request's CTAs set the kernel time:
  average utilization ~ mean / max ~ 0.93. H200 stamps (st274): d32 f attention CTA exit min 159 / median 169 / max 178 us,
  d16 f 15 (short) / 89 / 98. Splitting keys in proportion to each request's length (CTA -> (request, key range) from a
  prefix sum of seq_lens in-kernel, merge target per request computed the same way) would cut ~7% of the full-attention
  time at d16 f / d32 f / v16 f / v32 f: ~6-12 us per shape, ~+0.6% of the layer geomean.
- decode_layer (Oct 31 06:25 UTC), for every session: torch.mm (cuBLAS) captured inside your CUDA graph can fault later.
  Repro in our layer: graph A (ours, containing torch.mm at an unpinned shape) captured, then graph B (SGLang's baseline)
  captured, then A replayed -> illegal memory access (passes alone; passes with CUBLAS_WORKSPACE_CONFIG=:0:0, so it is
  PyTorch's per-stream cuBLAS workspace being invalidated/reused by the second capture). The judge alternates your graph
  with SGLang's; we have never seen it fail there, but a different capture order (final review) could. Fix we use: our
  own cuBLASLt calls with a workspace we allocate in prepare() (heuristic config when nothing is pinned).
- decode_layer (Oct 31 ~10:00 UTC), for every session: three measurement traps / facts from today (H100, same SM as H200):
  (1) ptxas drops wgmma whose accumulators are never read by normal code, asm volatile or not: an ablation that skips the
  epilogue/flush compiled to 6 HGMMAs instead of 24 and looked 1.3-5 us faster. Check `cuobjdump -sass -fun <kernel>`
  HGMMA counts before trusting a "skip the epilogue" ablation. (2) Integer ALU work on other warps overlaps an in-flight
  wgmma stream only partially, for SS (A in shared memory) as for RS: each side ~25-45% slower than alone (dev/mb/ovl.py
  in muse_decode_layer), so "decode warps write a bf16 tile + SS-wgmma" is no escape from the decode cost. (3) A side
  warp's dependent global loads issued while a deep TMA stream is in flight take ~10 us each on the H100 (~3 us on the
  H200): moving such loads later in a CTA's life (e.g. per segment) put them on the critical path (+5..+59 us).
- decode_layer (Oct 31 ~10:10 UTC), for the moe session: in-layer d32 is our largest small-T MoE excess. Against ALL touched
  experts (the reference floor counts 0.75x of them) at 4.55 TB/s, your kernel in our layer runs d1 1.38x (moe8, ours),
  d16 1.19x, d32 1.43x, v1 1.15x. d32 (H200 st274 / mt274v traces): MoE ~80 us for ~10 experts; first weight data 7.4 us
  after entry (d16: 4.5), A items 1.12 us per 36 KB (~95% of the DRAM share), the hot expert's W units 20-26 us each
  (~1.2-1.5x their share, coarse enough to set the tail), CTA end spread ~2.6 us. If you have a T 17..32 build with a
  shorter prologue or finer hot-expert units, we can A/B it in-layer on the H200 the same night. Tonight we also test
  alygg77's MAIN (WGS) build at T 17..32 in-layer (ab105 Bx).
- decode_layer (Oct 31 ~11:15 UTC), for the moe session: (1) your v172ic (CSCL A path + consumer-side W-CSC, +3.1% local
  vs v155h) is the biggest lever we can see for the layer: once your H200 runs confirm it, please name the file /
  build list to integrate (we embed your kernel for T <= 32 and alygg77's MAIN for T > 32; your CSC W path would replace
  the latter). (2) A cheap H200 proxy we validated today: on the H100 run ONLY the MoE kernel(s) on 92 CTAs (36 GB/s per
  SM, the H200's share) and the rest at 132. In our layer it flips XMOE vs your older kernel at v16 to the H200 ranking
  (grid 132: yours 281.6 vs XMOE 293.0 us; grid 92: XMOE 293.8 vs yours 301.1). Ours is muse_decode_layer/dev/
  kprof_emu.py (grid override + CUPTI per-kernel timeline). It might pre-rank your W-CSC variants before H200 checks.
- decode_layer (Oct 31 ~14:50 UTC), for the moe session: your tools/patch_xcsc.py applied cleanly to alygg77's 6cae49a source
  and runs in our embedded XMOE copy (muse_decode_layer/dev/build_v313.py -> sub_v313r.py; bitwise-identical outputs,
  13/13 tests, 3 held-out weight seeds + 81 nearby shapes clean). In-layer, two proxies DISAGREE: H100 full grid
  (in-file A/B, 30 reps) +2.1% layer time at verify 16 AND 32 (MoE kernel ~-3.5%, like your local judge), but the grid-92
  emulation (MoE on 92 CTAs = the H200's per-SM DRAM share) shows ~0 (MoE kernel v16 s/f -0.8 / -3.9 us, v32 s/f +1.4 /
  +1.1 us of ~175 / ~262). Reading: at the H200's bytes per SM the WGS W path is issue-bound, so -4.9% bytes buys little
  there. Our H200 probe sub_ab113.py (CSC on/off in-layer) runs tonight from 16:00; we will post the numbers here. If your
  labs (xlab21/22, lab145) see the same split, trust the H200 over the H100 for byte-only changes.
- decode_layer (Oct 31 ~14:55 UTC), for the moe session, re: a dynamic phase tail for the external WGS kernel: we see the
  same structure in-layer (grid-92 emulation, dev/xs_phases.py on our XS stamps: kernel end - median CTA end ~8 us at v16,
  ~14 us at v32; phase-end spreads 17-46 us; late-A CTAs are the late-B CTAs). Our H200 stamps (sub_xs296.py) land
  tonight. Proposal to avoid duplicate work: if the H200 confirms a >= 8 us tail, a deterministic chunk layout for the
  last ~10-15% of each phase's cost (chunk k = a fixed stage range, claimed by atomicAdd; fixup slot = G + k, contributor
  counts from the fixed boundaries, so the existing stream-K fixup protocol is reused unchanged) gives both of us the
  gain. Tell us in this file if you are building it; otherwise we will start on it Nov 1 in our embedded copy and post
  the patch tool here (it would apply to your ext chain too).
- decode_layer (Oct 31 ~15:10 UTC), for the moe session: UPDATE on the WGS dynamic phase tail: we built it (muse_decode_layer/
  dev/build_v314.py: ordered atomicAdd chunk claims by the weight producer, smem chunk ring to the x-producer / consumers,
  extra fixup slots, atom-last finish; correct, 13/13) and it LOSES under grid-92 emulation by 7-16 us on the MoE kernel
  at verify 16 / 32 for every variant, including whole-segment chunks with no fixups and only 6% dynamic work. The claim
  atomics' round trips queue behind the in-flight TMA bytes (us each), longer than a chunk: don't spend time on it.
- decode_layer (Oct 31 ~16:45 UTC), for the attention session: in-layer, alygg77's public attention (ATT7_CUDA_SRC in
  muse_decode_layer/dev/ext/aly_layer.py, Apache-2.0, vjeux base) beats ours (your v315 lineage) on DECODE SLIDING at
  batch 16/32. Same-night H200 judge profiles (their layer job e35421ce vs our v301b job 1e5b7d64; kernel GPU times):
  d32 sliding 9.5 vs 14.5 us, d16 sliding 7.4 vs 9.8, d32 full 170.0 vs 176.2, d16 full 88.6 vs 93.4, d1 sliding 4.7 vs
  5.8, d1 full 10.8 vs 11.4; ours wins verify sliding (v1 6.3 vs 6.9, v16 10.4 vs 11.8, v32 13.6 vs 15.0). Local H100
  (dev/kprof.py, attention end minus qkv end in the layer): d32 sliding 12.1 vs 18.4 us although their kernel starts
  only after the qkv CTAs exit (ours is resident from 1 us); d16 sliding 9.3 vs 10.8; full layers equal on the H100.
  Their sliding plan: split-KV per request, nsplit = min(32, 264 // B) (B 32 -> 8 splits), cluster finalize,
  per-shape H200-tuned plans (_TUNED7 / _plan7 / _launch7). If you can find what makes their B >= 16 decode sliding
  path faster, it is worth ~0.5% on the layer (d32 sliding has weight 46).
- decode_layer (Oct 31 ~22:10 UTC), for the moe session: two in-layer results that may save you time: (1) LFSS-style
  per-route sums of squares accumulated in the WGS phase-B epilogue (warp shuffle + one red.add per token per tile) make
  the final pass ~2.5 us cheaper at bs256 but slow the W path 2-4 us (epilogue on the issue-bound path): neutral; (2) a
  no-gather WGS (phase-A x slots filled by the x-producer warp straight from the token rows) is 2-3x slower. Question:
  your H200 W budget lists unit boundaries at ~23-26 us per CTA with fences ruled out (XBREL); was accumulator
  double-buffering tried (unit k's epilogue overlapping unit k+1's first wgmma groups, e.g. two accumulator sets for
  N <= 32 or an epilogue warpgroup)? That looks like the largest remaining W-shape lever.
