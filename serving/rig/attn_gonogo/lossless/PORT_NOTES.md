# Lossless Tier A verify attention: port notes

Source: `tierA_lossless.cu` (one file, own code: attn8 / attn8w / lean8s from the kernel track, rewritten for the
lossless numerics below; no LLX code, nothing from third parties). Python wrapper / launch plan: `tierA_lossless.py`.
Scope: q_len 8 (DFlash verify, uniform 8 tokens per request), Muse TP8 shard (Hq 16, Hkv 2, head dim 64; any even Hkv
with Hq = 8 Hkv works for attn8/attn8w), FP8 E4M3 KV cache, **page size 1**, sliding window 2048 (+RoPE) or full layer.

## What one launch does (replaces stock: FusedQKNorm -> set_kv_buffer -> q.to(e4m3) -> FA3 -> rms_norm_gate)
1. QK-norm (+ interleaved RoPE on sliding layers) of the block's 8 tokens with the stock rounding points:
   `x * rsqrt.approx.ftz(div.full(sumsq, 64) + eps)` -> bf16 -> RoPE `fma(xe, c, -(xo*s))`, `fma(xo, c, xe*s)` with
   (c, s) from `cos_sin_cache[positions]` -> bf16 -> e4m3 (RN, satfinite). The f32 sum of squares is accumulated in
   the same tree as the Triton kernel (see `norm_lanes`), so Q (e4m3) and the new K rows are bit-identical to stock.
   V rows: bf16 -> e4m3. Non-unit k/v scales: `bf16(x / scale)` -> e4m3, as `baseline.py` does.
2. Writes the 8 new K and V rows per request at `cache_loc` (exactly one CTA per request and KV head writes them).
3. Attention: S = Q.K^T (e4m3 x e4m3 -> f32), running max in f32, `P = ex2.approx(S*cs + (8 - m))` in f32
   (FA3's FP8 offset), row sum of the unrounded f32 P, P -> e4m3 for P.V (f32 accumulate). lean8s: same, with
   Q / K / P / V e4m3 values converted exactly to f16 for `mma.sync` (f32 accumulate).
4. Merges across CTAs in f32 (cluster DSMEM, then global workspace when K > 1).
5. Output: `x = bf16(o * (rcp.approx(l) * v_scale))` (FA3 epilogue), then the serving norm-gate arithmetic: f32
   sum of squares, `rsqrt(ss/64 + eps)`, `(x * rstd) * rcp(1 + exp2(-log2e * g))`, one bf16 rounding.

## Entry point (`run`, pybind in the .cu; or `tierA_lossless.run(...)` which also picks the plan and workspaces)
```
run(qkv, positions, cos_sin, cache_seqlens, page_table, cache_loc, k_cache, v_cache, k_scale, v_scale,
    gpart, counter, out, kernel, K, C, window, norm_lanes, qk_scale, eps)
```
| arg | dtype / shape | r/w | serving source |
|---|---|---|---|
| qkv | bf16 [8B, (2Hq+2Hkv)*64] = [8B, 2304], row stride any, inner contiguous | r | `qkv_proj` output (q, k, v, gate) |
| positions | int64 [8B] | r (sliding) | `positions` |
| cos_sin | f32 [max_pos, 64], cos (32) then sin (32) | r (sliding) | `rotary_emb.cos_sin_cache` |
| cache_seqlens | int32 [B], cached tokens + 8 | r | `forward_metadata.cache_seqlens_int32` |
| page_table | int32 [B, W] (any W; 131072 in the server), cache row per position | r | `forward_metadata.page_table` |
| cache_loc | int64 [8B], cache row of each new token | r | `out_cache_loc` |
| k_cache, v_cache | e4m3 [rows, Hkv*64] (any view with that byte layout) | r + w (8B rows) | layer's K/V buffers |
| k_scale, v_scale | f32 [] (1.0 in serving) | r | ones tensor |
| gpart | f32 [B * Hkv/2 * K * 128 * 68] workspace | r/w (K > 1) | allocate once, zeros |
| counter | int32 [B * Hkv/2 * C] workspace | r/w (K > 1) | allocate once, zeros |
| out | bf16 [8B, Hq*64] | w (all rows) | input of `o_proj` |
| kernel | 0 attn8, 1 attn8w, 2 lean8s | | plan |
| K, C | clusters per request (1..16), CTAs per cluster | | plan (lean8s: ignored, 1 x 16) |
| window | 2048 (sliding, RoPE on) or 0 (full, no RoPE) | | layer type |
| norm_lanes | 32 or 16 (stock Triton QK-norm layout, below) | | plan |
| qk_scale | head_dim^-0.5 * qk_scale_factor (the FA3 softmax scale) | | `self.scaling` |
| eps | rms_norm_eps (1e-5) for both the QK norm and the output norm | | config |

`norm_lanes`: the stock Triton QK-norm (`_qk_rms_norm_fwd_kernel`, 4 warps) picks BLOCK_M by its row count
`n_rows = 8B * heads`, which changes its f32 reduction tree. With the FA3 backend the norm runs without the fused KV
store (`heads = Hq + Hkv = 18`): n_rows < 1024 (B <= 7) -> BLOCK_M 4 -> `norm_lanes = 32`; n_rows < 8192 (B <= 56) ->
BLOCK_M 8 -> `norm_lanes = 16`. (With the fused store, heads = 20: B <= 6 -> 32, B <= 51 -> 16.) BLOCK_M >= 16 is not
mirrored (B > 56). Only the bits of Q / new K depend on it, not correctness.

## Launch plan (static per CUDA-graph bucket; the per-CTA key ranges come from `cache_seqlens` on the device)
- sliding, B = 1: lean8s (grid (16, 2*Hkv*B), cluster 16, 256 threads) if `max_active_clusters(2, 16) >= 2*Hkv`,
  else attn8 C 12.
- sliding, B >= 2: attn8, K = 1, C = the largest of (12, 6, 3) with `max_active_clusters(0, C) >= B` (all clusters
  co-resident; H100: C 12 for B <= 7, C 6 up to the C-6 capacity, then C 3). Measured: C 12 beats C 6 by ~2 us for
  B 3..7 and loses (second wave) at B 8 (`plan_sweep_slide.log`).
- full: attn8 for B <= 2, attn8w for B >= 3. With `per = (SMs // 8 * 8) // B` CTAs per request, (K, C) maximises
  K*C over C in (16, 8, 4, 2, 1), C <= per, with K = min(per // C, max_active_clusters(kernel, C) // B, 16); ties go
  to the larger C. Measured override on 132-SM parts: B = 4 -> attn8w K 7 C 4 (the rule's K 16 C 2 was 8 us slower);
  the rule's choice was best or within noise for B 1, 2, 3, 5, 6, 7, 8, 10, 12 (`plan_sweep*.log`).
- attn8 / attn8w grid: (C, K * B * Hkv/2), 384 threads (1 producer + 2 consumer warpgroups), cluster (C, 1, 1).
- H100 plans for every server bucket: `plans_h100.txt` (also `plan` in `test_all_final.json`).
- The plan does not depend on the sequence lengths: any length up to the page-table width works with the same grid.
  Full layers give each of the K*C CTAs of a request `ceil(ceil((s+8)/(K*C))/64)*64` keys; trailing CTAs of short
  requests get none and push empty partials. Sliding layers split the request's window (<= 2047 cached keys + 8).
  K is clamped to 16 (`merge_global`; the host checks it; K > 16 silently produced wrong output in the old code).

## Shared memory, clusters, SM-count dependence
- attn8 / attn8w dynamic smem = `layout8(C).total` (+1 KB static): C=1 228,176 B; 2 219,984; 3 217,568; 4 215,888;
  6 215,696; 8 213,840; 12 214,288; 16 212,816 -> 1 CTA/SM (needs the 227 KB opt-in,
  `cudaFuncAttributeMaxDynamicSharedMemorySize`; set by `run`). lean8s: 90,704 B (2 CTAs/SM).
- Cluster sizes 12 and 16 are non-portable: `cudaFuncAttributeNonPortableClusterSizeAllowed` (set by `run`).
- No co-residency requirement for correctness: clusters only sync internally; cross-cluster merges (K > 1) use a
  self-resetting arrival counter (last arriver merges), never a spin wait, so any SM count works (fewer SMs = more
  waves). The plan's caps come from `cudaOccupancyMaxActiveClusters` on the actual kernel, so other GPUs (e.g. 114- or
  144-SM parts) get their own (K, C). Registers: attn8 128, attn8w 168 (setmaxnreg 56 / 224), lean8s 104; no spills.
- PDL: kernels execute `griddepcontrol.wait` before reading qkv and `griddepcontrol.launch_dependents` early; both are
  no-ops unless launched with programmatic stream serialization.

## Before CUDA-graph capture
- Build the module (JIT `load` or AOT) and call `max_active_clusters` for the plan (it sets the kernel attributes).
- Allocate `gpart` / `counter` (zeros) per (B bucket) for the largest K and C used; they self-reset after every call, so
  one pair can be shared by all layers of a forward (sequential on one stream) but not by concurrent streams.
- `out` can be any bf16 buffer; the kernel writes every row.

## Padding / edge cases
- CUDA-graph padding requests (`seq_len_fill_value` 1, page-table row of zeros, cache_loc 0): finite output; their 8
  tokens all write row 0 (the reserved padding slot), like stock `set_kv_buffer`.
- Requests shorter than the window are handled (window lower bound clamped at position 0); tested with 1,500 tokens.
- The page table is read only for positions < s (cached keys); the block's own keys come from the kernel's prologue.

## Measured on the local H100 (all numbers measured; none estimated)
Timing (`bench_lossless_final.json`): CUDA-graph replays, 256 MB read before each (cold L2), implementations
interleaved, median of 100, empty-graph replay subtracted; harness recipe (ctx 80,000, +-7.5% spread for B > 1, soft
keys / coherent values), each request on consecutive cache rows. us per call:

| B | sliding: stock | lossless | x | full: stock | lossless | x | plan (sliding / full) |
|---|---|---|---|---|---|---|---|
| 1 | 24.67 | 4.96 | 4.97 | 38.66 | 21.23 | 1.82 | lean8s / attn8 K15 C8 |
| 2 | 25.54 | 10.24 | 2.49 | 49.95 | 34.19 | 1.46 | attn8 C12 / attn8 K15 C4 |
| 3 | 25.86 | 10.40 | 2.49 | 61.97 | 36.18 | 1.71 | C12 / attn8w K5 C8 |
| 4 | 25.23 | 10.40 | 2.43 | 71.17 | 47.06 | 1.51 | C12 / attn8w K7 C4 |
| 5 | 25.92 | 10.40 | 2.49 | 86.46 | 50.56 | 1.71 | C12 / attn8w K3 C8 |
| 8 | 27.65 | 12.53 | 2.21 | 118.85 | 81.28 | 1.46 | C6 / attn8w K8 C2 |
| 12 | 29.25 | 12.77 | 2.29 | 172.13 | 107.02 | 1.61 | C6 / attn8w K5 C2 |
| 16 | 30.58 | 13.31 | 2.30 | 209.71 | 133.84 | 1.57 | C6 / attn8w K4 C2 |
| 24 | 39.46 | 18.54 | 2.13 | 456.54 | 201.01 | 2.27 | C3 / attn8w K5 C1 |
| 32 | 36.85 | 18.83 | 1.96 | 402.48 | 259.39 | 1.55 | C3 / attn8w K2 C2 |

With the page table padded to 131,072 columns the lossless times are the same or 0.1-1.6 us lower (same kernels).
Stock B24 full (456 us) is slower than stock B32 full: FA3's own split choice, reproducible.

Cost of the lossless edits vs the earlier (non-lossless) Tier A build, same plan: sliding +1.2-1.6 us (+11-16%),
lean8s +1.0 us, full +2-5% at B >= 8, +8-10% at B 1-2. Attribution with timing-only variants (`variants/`,
`bench_attrib.json`): the f32 row sum of the unrounded P costs nothing measurable; reading RoPE (cos, sin) from the
table (a dependent load: positions -> table row) costs 0.2-0.6 us on sliding calls (0 on full); the remainder
(f32 cluster partials, the attn8w intra-CTA merge, stock rounding points) was not split further.

Correctness (`test_all_final.json`, `harness_check.json`):
- every server verify bucket B in {1..8, 10, 12, 16, 20, 24, 28, 32} x {sliding, full}, + B1 with a 1,500-token
  context, mixed lengths 2,000..131,000 per batch, page table 131,072 wide, a CUDA-graph padding request (B >= 3):
  new K and V cache rows byte-identical to `baseline.py` (0 differing bytes in all 32 cases); outputs finite
  everywhere (incl. the padding request and the short request); two runs bitwise identical; output rel L2 vs the FP32
  reference within +-0.0005 of the stock chain's, max abs within a few %.
- harness `check_implementation` on harness inputs (layouts a and b, B 1, 2, 3, 4, 8, 16, 32, both layers): all pass for
  both; lossless rel L2 2.6-7.0%, stock 2.6-7.1% (lossless lower on B >= 8 full: 2.6-2.9% vs 2.8-3.5%).
- B1 sliding through attn8 (the fallback when 16-CTA clusters do not fit) also passes (`test_b1s_attn8.json`).

## Not done / follow-ups
- RoPE latency: passing per-token (cos, sin) rows gathered once per step (`cos_sin_cache[positions]`, [8B, 64] f32,
  shared by every sliding layer) would remove the dependent table load (worth up to the measured 0.2-0.6 us per
  sliding call); needs a decoupled producer / consumer start-up barrier to also hide the remaining load.
- Plans were swept on H100 for full B 1-8, 10, 12 and sliding B 3-8 only; other buckets use the rule.
- Page size 1 only; q_len 8 only; Hq = 8 Hkv; window 2048 for lean8s; B <= 56 for bit-identical Q / K (`norm_lanes`).
- Non-unit k/v scales follow `baseline.py` (bf16(x / scale)); serving uses unit scales.

## Files (all in `rig/attn_gonogo/lossless/`)
`tierA_lossless.cu` (kernels + host + pybind), `tierA_lossless.py` (plan, workspaces, `kernel_fn`), `test_lossless.py`
(checks a-d), `errcheck_harness.py`, `bench_lossless.py`, `plan_sweep.py`, `summarize_lossless.py`, run scripts
`run_lossless.sh` / `run_final.sh` / `run_sweep2.sh`, logs and JSON next to them; `ptx/` the stock Triton QK-norm
PTX used to mirror its reduction (`dump_qknorm_ptx.py`); `variants/` timing-only attribution builds (wrong outputs).
Build: `torch.utils.cpp_extension.load("tierA_lossless", ["tierA_lossless.cu"], extra_cuda_cflags=["-O3",
"-gencode=arch=compute_90a,code=sm_90a"])` (~65 s), in the kernel-track image (torch 2.14, CUDA 13.0).
