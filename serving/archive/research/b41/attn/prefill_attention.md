# Prefill attention, timed alone (Batch 41, job 2)

**Labels:**
- V = read in the tree (`wt-b` = patch-N's attention path);
- M = measured;
- R = read in an outside source today;
- E = estimate.

**Outside sources** (generic queries only):
- the FlashAttention-3 paper, arXiv 2407.08608 v2;
- upstream FlashAttention `hopper/` headers, saved in `ext_fa3/`, untrusted copies, read only. The judge runs
  sgl-kernel's prebuilt fork of them (`sgl_kernel` 0.4.10), whose source is not on this box.

**Files:**
- `attn_tflops.py` (+ `attn_tflops_pf.log`): TFLOPS per FA3 call from an nsys sqlite;
- `cases.py` (+ `.log`): FLOPs and time for the asked cases;
- `bench_fa3.py`: a standalone kernel benchmark for the H100. Not run: the GPU is busy.

## Answer first
**The prefill attention kernel is not far below what FA3 FP8 can do at head dim 64.**
- On the H100 rig at one rank's shapes it runs:
  - full (causal) layers at 600-622 TFLOPS per call;
  - sliding layers at 380-463 (440-447 aggregated);
  - M: two captures from Nov 12, `rig/prof/pf1`, `pfB`; same kernel today.
- **Ceiling.** At head dim 64, every softmax exponential is paired with only 4 x 64 = 256 matmul FLOPs. The H100's
  3.9 TFLOPS of special functions (R, paper) therefore caps hdim-64 attention near 1.0 PFLOPS, half the FP8 tensor
  peak. 617 TFLOPS is 62% of that cap, which is typical of FA3's softmax/MMA overlap (E).
- **Published figure.** The paper gives hdim-64 FP8 only in figures (appendix C.2, Fig. 9), not in text (R). There is
  no published number we are "far below".

**Share of the work (per rank):**

| Case | Attention | Share |
|---|---|---|
| A 16,384-row chunk at 37K context | 64 ms | about 10% of a 0.64 s chunk |
| A 16,384-row chunk at 74K context | 129 ms | about 20% |
| A whole 74K first turn | 355 ms | about 12% (Batch 37 assumed 14% at 500 TFLOPS) |
| A 753-row later turn at 80K | 7 ms | about 4% of the 1-user later-turn TTFT |
| An SP later-turn batch of 8 x 753 rows at 80K | 56 ms per forward | the largest relative share (E: 20-25% of such a batch) |

**No cheap kernel-side lever exists:**
- tiles are compiled into the prebuilt wheel;
- the runtime knobs (pack-GQA, splits, scheduler metadata) are already at their best values;
- the measured rate is near the practical cap.

**The one call-pattern idea with an upside is pipelining attention per SP part** (section 5):
- worth +0.3..+1.0% score (E);
- needs wt-c's block-cyclic layout, `sm_margin` or copy-engine collectives, and a bit-identity test that
  `bench_fa3.py` already contains.

## 1. What the Muse prefill path calls
**Call chain** (V):
1. `MuseSpark1xAttention.forward` (`models/muse_spark.py:571-575`) calls `self.attn(q, k, v, forward_batch,
   save_kv_cache=True)`, which goes through `RadixAttention` to `FlashAttentionBackend.forward_extend`
   (`layers/attention/flashattention_backend.py:1476`).
2. That function:
   - writes the chunk's K/V into the FP8 cache (`set_kv_buffer`, :1538-1549);
   - casts q to e4m3, passing K/V descales only if the layer has scales (`prepare_paged_mha_query`, :1408-1439);
   - sets the sliding window to `(2047, 0)`, i.e. 2,048 keys including self. `sliding_window - 1` is applied at
     `muse_spark.py:286-290` (:1557-1571).
3. Sliding layers read through the SWA pool's translated page table (`swa_page_table`, :1673-1681); full layers
   through the full pool's (:1674).
4. The call: `flash_attn_with_kvcache(q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q, causal=True,
   window_size, num_splits=self.num_splits, ver=3)` (:1789-1807).
   - `num_splits` is 0, i.e. FA3's heuristic, unless deterministic (:338-339).
   - FA3 comes from `sgl_kernel.flash_attn` (:281-288): the prebuilt `torch.ops.sgl_kernel.fwd`.
   - Muse defaults to the fp8_e4m3 KV cache (`arg_groups/overrides.py:318-320`). Page size is 1, which prefill-aware
     SWA requires (:259).

**The instantiation** (M, demangled names in the captures):
`flash::FlashAttnFwdSm90<CollectiveMainloopFwdSm90<2 stages, cluster 1x1x1, tile 192 x 160 x 64, hdimV 64,
float_e4m3_t, float accumulators, Sm90, Is_causal, Is_local, ...>, CollectiveEpilogueFwd<..., bf16 out>,
VarlenDynamicPersistentTileScheduler<192, 160, 384, 128, Split 0, PackGQA 1, WarpSpecialized 1, LPT 1, Sort, 1>>`.

| Layer type | Is_causal | Is_local |
|---|---|---|
| Full | 1 | 0 |
| Sliding | 0 | 1 |

- Launch: 512 threads per CTA (3 MMA warpgroups + 1 producer warpgroup), 128 registers per thread, 78,848 B of
  dynamic shared memory, grid 132. It is persistent: one CTA per SM, holding the SM's whole register file.
- Each call is preceded by `flash::prepare_varlen_num_blocks_kernel` (2.6-3.8 us).
- Verify-sized extends use a 64 x 128 tile variant plus `FlashAttnFwdCombine`.
- **Template-argument mapping (E):**
  - Upstream's mainloop takes 12 bools (`ext_fa3/mainloop_fwd_sm90_tma_gmma_ws.hpp:31-33`, R); the fork's takes 13.
  - The reading consistent with both upstream's FP8 hdim-64 tile rule `{192, 160, MmaPV_is_RS, IntraWGOverlap}`
    (`ext_fa3/tile_size.h:42-43`, R) and the scheduler's Split 0 / PackGQA 1:
    - Is_causal / Is_local as above;
    - Has_softcap 0, Varlen 1, **PagedKVNonTMA 1**, AppendKV 0, HasQv 0;
    - one fork-specific bool 0;
    - MmaPV_is_RS 1, IntraWGOverlap 1, **PackGQA 1**, Split 0, V_colmajor 0.

## 2. How it reads the paged cache, masks, and handles GQA
R: upstream `ext_fa3/paged_kv.h`; I assume the fork's paged path is the same.

**Loads.**
- **No TMA.** Page size 1 forces the non-TMA path (PagedKVNonTMA).
- **Per 160-row KV tile, the producer warpgroup (128 threads):**
  - `load_page_table` (:135-150) reads one int32 page-table entry per row (`page_idx = row / page_size`) and turns it
    into a row pointer, shared across lanes by warp shuffle;
  - it then issues 16-byte `cp.async` copies (`SM80_CP_ASYNC_CACHEGLOBAL_ZFILL`).
- **Row size.** One KV head's row is 64 FP8 values = 64 B, i.e. 4 copies. That is 640 copies for a K tile and 640 for
  a V tile.
- **Layout.** In the `[slot, 2 KV heads, 64]` layout, each head reads half of every 128-B token row.
- **Locality.** Every row is an independent gather. A fresh prompt's consecutive slots help only through cache-line
  locality; nothing in the kernel exploits contiguous runs.
- **FP8 V** is transposed in shared memory before the PV GEMM (R, paper: "in-kernel transpose of tiles of V after
  loading them into SMEM").

**Causal masking.**
- Each M tile walks KV tiles from its last block down to 0.
- `n_block_max = ceil((m_tile_end + seqlen_k - seqlen_q) / 160)`, aligned bottom-right, so a chunk with a prefix sees
  the whole prefix. (FA3's block-info rule from memory, not re-read today; `bench_fa3.py` `parts4` exercises it.)
- Only the tiles on the diagonal take the masking path. The LPT persistent scheduler hands out the longest M tiles
  first.

**Sliding window.** `n_block_min` follows the window, and both edge tiles are masked. Per 24-token M tile about 14
tiles of 160 are loaded for 2,048 keys. That, plus the masking and the short loop (prologue / epilogue per M tile),
is why sliding layers run at about 73% of the full layers' rate (E).

**GQA.** PackGQA packs the 8 q heads of a KV head into M: one 192-row M tile = 24 tokens x 8 heads. Each K/V tile is
loaded once per 24 tokens per head group and serves all 8 heads. Work units = ceil(L x 8 / 192) M tiles x 2 KV heads
x requests.

## 3. Measured on the H100 (M: `attn_tflops_pf.log`)
**Setup:**
- rank-shaped 5-layer model `muse-L5-rank`: 16 q / 2 KV heads, d 64, window 2048, 1 full + 4 sliding layers;
- one 74,307-token prompt (33 cached) in 16,384-row chunks;
- TP1;
- sgl-kernel's FA3 as today.

| Chunk (rows, prefix) | Full layer | Sliding layer |
|---|---|---|
| 16,384, 33 | 890 us, 620 TFLOPS | 280 us, 461 |
| 16,384, 16,417 | 2,665 us, 620 | 308 us, 446 |
| 16,384, 32,801 | 4,420 us, 622 | 305 us, 450 |
| 16,384, 49,185 | 6,198 us, 621 | 309 us, 445 |
| 8,738, 65,569 | 4,148 us, 603 | 176 us, 418 |
| All (pf1 / pfB) | 617 / 602 TFLOPS | 447 / 440 TFLOPS |

- FLOPs = 4 x 64 x 16 x attended pairs.
- Pairs:
  - full: `L*P + L(L+1)/2`;
  - sliding: the sum over rows of `min(P + i + 1, 2048)`.
- The H200 has the same 132 SMs and clocks. A compute-bound kernel should run at the same rate there (E).

## 4. The asked cases: one rank, 62 layers (16 full + 46 sliding), at the measured rates (`cases.log`)

| Case | TFLOP per full layer | TFLOP per sliding layer | Forward TFLOP | Time (full + sliding) |
|---|---|---|---|---|
| 16,384 rows at 37K context (prefix 20,616) | 1.933 | 0.137 | 37.3 | 50.1 + 14.1 = **64 ms** |
| 16,384 rows at 74K context (prefix 57,776) | 4.427 | 0.137 | 77.2 | 114.8 + 14.1 = **129 ms** |
| 753 rows at 80K context (prefix 79,247) | 0.246 | 0.006 | 4.2 | 6.4 + 0.7 = **7 ms** |
| 8 x 753 rows at 80K (an SP later-turn batch) | 1.965 | 0.051 | 33.8 | 50.9 + 5.2 = **56 ms** |
| A whole 74,160-token first turn | | | 208 | **355 ms** |

**The 753-row turn** gets 2 KV splits from FA3's heuristic (`ext_fa3/heuristics.h`, R):
- 64 M blocks are fewer than 0.8 x 132;
- 2 splits give 97% wave efficiency;
- plus a combine kernel.

So it should run near the full rate (E). `bench_fa3.py` measures it.

## 5. What to measure on the H100, and how
**The prefill rate is already measured.** A capture of the 20-layer one-rank model would give the same per-call
numbers (same shapes, 5 full layers instead of 1).

**Run instead** (about 1 minute; no server; GPU lock taken):
```
docker exec okc-serve bash -c 'cd /tmp && python /work/serving/research/b41/attn/bench_fa3.py'
```
For each of the 5 cases x {full, sliding} it prints time and TFLOPS for:
1. `paged`: the production call, consecutive slots;
2. `paged-shuf`: a random page table, the worst-case gather;
3. `varlen`: contiguous K/V through `flash_attn_varlen_func` (TMA loads). This is what paging costs. It also
   reports whether the result is bit-identical to `paged`; it should be, since the tile is the same for FP8 hdim 64.
4. `margin16`: `sm_margin=16`, the price of leaving SMs to a concurrent collective;
5. `parts4`: the 16K chunk as four 4,096-row calls with growing prefix. Its time, and whether it is bit-identical to
   one call.

**From a server capture:**
- Kernel names:
  - `flash::FlashAttnFwdSm90<...CollectiveMainloopFwdSm90<2, ..., cute::tuple<C<192>, C<160>, C<64>>, 64,
    cutlass::float_e4m3_t, float, cutlass::arch::Sm90, (bool)1, (bool)0, ...` for full layers;
  - `(bool)0, (bool)1` in those positions for sliding layers;
  - `flash::prepare_varlen_num_blocks_kernel` beside each call;
  - `flash::FlashAttnFwdCombine` only when KV is split.
- Then: `python3 -I attn_tflops.py X.sqlite --config <model>/config.json --prompt N --cached C [--chunk 16384]` for
  one chunked prompt, or `--rows 753 --prefix 79247` for one later turn (from `rig/prof_turns.sh`).
- By hand: TFLOPS = 4 x head_dim x q_heads x pairs / duration, with the pairs formula of section 3.

## 6. If it were far below: lossless options inside `python/sglang/`
**Tiles and builds.** Compiled into the prebuilt wheel (`sgl_kernel` 0.4.10). A patch cannot rebuild it, so no.

**FA3 runtime knobs, all already at their best:**
- `pack_gqa`: on for varlen;
- `num_splits`: 0 = heuristic; 1 for chunks, 2 for one later turn;
- scheduler metadata: the prepare kernel is 3 us per call.

**Varlen on contiguous K/V** (non-paged, TMA). Only possible where the chunk's and the prefix's slots are contiguous,
which is not guaranteed after radix-cache reuse.
- Numerics: probably bit-identical (same tile).
- Worth it only if `bench_fa3.py` shows `varlen` well ahead of `paged`. I expect under 10%: the kernel is
  exponential-bound and the loads are hidden (E).

**FA4 for prefill** (`--prefill-attention-backend fa4`, if editable on the judge). On Hopper the backend skips the
q -> FP8 cast for FA4 prefill (`flashattention_backend.py:1430`), so Q stays bf16 against the FP8 cache.
- That changes the arithmetic class (more precise, so allowed, but not stock's), and FA4's Hopper forward is less
  mature.
- Rig A/B only; not recommended.

**Per-part attention under pipelined SP (the one with an upside, E).**
- **Idea:** with wt-c's block-cyclic layout, SP part p is the contiguous token range p. Each part's attention can be
  its own FA3 call (`cache_seqlens = prefix + (p + 1) * part`). That lets the gather of part p+1 and the o_proj
  reduce-scatter of part p-1 run while part p's attention computes. Full layers take 3.1-7.2 ms of attention per 16K
  chunk.
- **Bit-identity argument:**
  - each query row sees the same KV tiles in the same order;
  - a different M-tile grouping can only add a fully masked tile, first (causal) or last (window);
  - such a tile contributes exact zeros: `row_max` stays -inf, so the rescale factor is 0 times a zero accumulator,
    or 1 with P = 0;
  - one corner: an exact -0 / +0 in a sum of zero.
  - `bench_fa3.py` checks it (`parts4`).
- **Catch:** FA3's persistent CTAs take every SM's whole register file (512 threads x 128 registers). An SM-based NCCL
  kernel cannot co-reside, so this needs `sm_margin` or NCCL 2.30.7's zero-SM copy-engine all-gather (unverified on
  Hopper; it has no reduce-scatter).
- **Net (E):**
  - gross: about 0.9-1.1 ms of exposed collective time per full layer (Batch 38's pipeline model);
  - minus about 12% FA3 slowdown at margin 16 (0.4-0.9 ms);
  - gives +0.2..+0.6 ms per full layer, i.e. -3..-10 ms per 16K chunk, **+0.3..+1.0% score**.
  - Sliding layers' attention (0.3 ms) is too short to hide much.
- **Not compatible with patch-N's contiguous layout:** there a gathered part is rank-major, not one token range.
