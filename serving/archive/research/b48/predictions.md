# Batch 48 job 2: predictions for the 32-user checks (written Nov 15, about 11:40 UTC, before the runs)

**Reference:** the same configuration on Nov 15. Check 3 gave 28,448 tok/s/GPU, TTFT first p90 83.78 s, later
1.414 s, decode p50 84.7, cache hit 0.92, memory -9.4 GB, startup 281 s. The scored run gave 28,655 / 83.99 s.
One 32-user rep is about ±1%.

**Model (Batch 36 wall model, check 3):**

| Part | Time |
|---|---|
| Wall | 146.6 s |
| First wave | 145 chunks x 0.637 s = 92.3 s |
| Later-turn prefill | 15-20 s (about 40 SP batches of 6.1K rows) |
| Decode | 27-31 s |
| Unexplained | 6-7 s |

- TTFT first p90 = 0.903 x first wave.
- tok/s scales as 1 / wall.

## 0. Must-fix before check 2 runs (V): the lending JIT module compiles on first use, inside the measured run
**Mechanism:**
- `muse_spark_expert_lending` (mask / count / pack kernels) is loaded by `@cache_once _jit_module()`, which only
  `mask_lent_routes` / `pack_borrowed_rows` call. That happens in the first lending pass, i.e. the first 16K-row
  chunk of the benchmark.
- Nothing calls it at load: Muse has no `precompile_kernels_after_loading`, and `prepare` loads only `cuda_ipc`.
- Prefill graph capture (≤ 2,048 rows) never lends (threshold 8,192).
- The judge starts from a fresh image, so the JIT cache is cold. The rig's warm cache (`~/.cache/sglang/jit`, or
  `SGLANG_JIT_CACHE_DIR`) hides this.
- All 8 ranks wait on one compile (build lock in `jit/utils/compile/loader.py`).
- R adds no SP-only JIT module: its verify-attention, RMSNorm and expert-kernel variants all compile during graph
  capture.

**Cost if unfixed:**
- One stall of the compile time (E 10-30 s: nvcc with the tvm-ffi headers) at the first chunk. It lands on every
  first-turn TTFT.
- TTFT first about +10..+30 s, tok/s about -6..-18%. Check 2 would lose to check 1 for a reason unrelated to
  lending.

**Fix (one line):**
- Call `lending_ops._jit_module()` at the end of `prepare` (once per process; cheap after the first), or add a Muse
  `precompile_kernels_after_loading` that does it.
- **Check the size on the rig (CPU-only compile, about 1 min, when no rig server runs):**
  `SGLANG_JIT_CACHE_DIR=$(mktemp -d) python -c "import time; from sglang.kernels.ops.moe.muse_spark_expert_lending import _jit_module as j; t=time.time(); j(); print(time.time()-t)"`

## Check 1: patch-R + scored flags (pipelined SP attention collectives, F1 norm, API rider)
**Per-part changes:**
- **First wave:** -0.4 ms per layer-chunk (range 0.3-0.5) x 62 layers = -25 ms per chunk (18-31) -> **-3.6 s**
  (-2.7..-4.5).
- **Later-turn SP batches** (about 6.1K rows; overlap scales with the collective size, E): about -0.15 ms per layer
  x 62 x 40 batches -> -0.2..-0.5 s.
- **Decode:** F1 at -4 us per layer per step x 62 x about 1,018 steps -> -0.15..-0.6 s.
- **API rider:** host-side; mostly later-turn TTFT. Wall -0..-0.5 s.

**Wall:** 146.6 -> 140.6..143.3 s (central 142.2).

| Metric | Prediction |
|---|---|
| tok/s/GPU | **29,100-29,650** (central 29,330, +3.1%); with run noise 28,800-29,950 |
| TTFT first p90 | **79.7-81.4 s** (central 80.5) |
| TTFT later p90 | 1.3-1.4 s |
| decode p50 | 84-87 |
| cache hit | 0.92 |
| memory vs stock | **-9.1..-9.7 GB** (no new device buffers of note) |
| startup | 270-295 s |
| gates | KL / agreement as Nov 15 (prefill KL about 0.05). F1 is bit-identical by local proof |

Below 28,700 means pipelining did not deliver on the judge. TTFT first then stays near 83-84 s.

## Check 2: patch-S + `--layernorm-sp-lend-experts` + scored flags (= R + lending), assuming item 0 is fixed
**Lending's increment:**
- The expert stage of the slowest rank on the judge is about 4.0-5.0 ms per MoE layer per 16K chunk (E: about half
  of the chunk's ~0.54 s non-attention time over 60 MoE layers).
- At x0.83 that saves **0.68-0.85 ms per layer**. The bench's x0.827 already includes the borrower's call and the
  donors' smaller savings.
- x 60 layers = 41-51 ms per chunk.
- Less the per-layer host readback/plan bubble (0-0.05 ms) -> first wave **-5.5..-7.4 s**.
- Widened for how uneven the judge's routing really is: **-4..-7.5 s** (central -6 s).
- Later-turn SP batches (about 6.1K rows) are below the 8,192-row threshold, so no lending there.
- The 0.9 GB scratch comes out of the KV pool (about 5% of the 1.89M full-KV tokens; post-capture KV sizing): later
  turns +0..+0.5 s.

**Wall:** R's 142.2 -> **134.5-138.5 s** (central 136.2).

| Metric | Prediction |
|---|---|
| tok/s/GPU | **30,100-31,000** (central 30,600, +7.6% on the Nov 15 check, +4.3% on R); with noise 29,800-31,300 |
| TTFT first p90 | **73.5-77.0 s** (central 75.1) |
| TTFT later p90 | 1.3-1.5 s |
| decode p50 | as R. Lending never runs in decode |
| cache hit | 0.90-0.92 |
| memory vs stock | **-9.0..-9.8 GB**, same as R |
| startup | R + 5-15 s (62 gloo gathers, about 868 IPC opens, the 0.9 GB scratch) |
| gates | prefill KL within noise of R (one extra bf16 rounding on borrowed routes). Agreement unchanged |

**Why memory should not move:**
- The scratch is allocated at load, before KV sizing, inside `--mem-fraction-static`.
- Peer mappings are virtual address space. Opening an IPC handle creates no context on the peer GPU (Batch 46, R).

## If S misses: which reading points to which cause
| Reading (S vs R from the same night) | Most likely cause | Check |
|---|---|---|
| TTFT first ≥ R + 5 s and tok/s below R, with later TTFT and decode p50 normal | **one-time stall in the first chunk:** the JIT compile of item 0 | did patch-S include the precompile? |
| TTFT first ≈ R (within 1 s), tok/s ≈ R | **no effective lending:** the judge's routing is near-balanced (busiest/mean < 1.15), or no loans pass `_MIN_MOVED_ROUTES` | rig replay of the judge-like routing; a loans-per-layer counter in the next patch |
| TTFT first R - 1..3 s only | lending works but smaller: the expert share on H200 is lower than assumed, or donors save less (T2 model: x0.80 instead of x0.77) | expected under T2; not a bug |
| TTFT first higher than R by 0.5-1.5 s, nothing else odd | **pull serialized:** an SM-copy path, or the pull not overlapping (0.05-0.1 ms x 60 x 145) | nsys on the judge is impossible; check that `copy_` stays a peer `cudaMemcpyAsync` (no `.to(device)` / cross-device tensor) |
| startup > R + 30 s | IPC open / gloo gather cost (868 mappings), or a JIT compile at load | startup log timestamps around "Load weight end" |
| memory > R + 0.5 GB | mapping or driver cost of the peer mappings, or the scratch counted outside the static fraction | `over_stock_gb` |
| cache hit < 0.90 or TTFT later > 1.6 s | KV pool shrink (0.9 GB) costs later turns | shrink the scratch to 1 slot (job B of Batch 47) |
| decode p50 lower than R | unexpected: lending never runs in decode. Suspect KV / memory pressure | |
| prefill KL or agreement worse than about +0.02 vs R | a lending correctness bug: wrong scale, stale peer pointer, or scratch reuse race | rerun the forced-lending pair with the judge's flags |
| startup crash with a `cudaIpc*` error | too many mappings or peer resources (DWDP's ~928 fabric entries on GB200 is the nearest number) | fall back to fewer handles: one exported segment per rank (pack all layers in one allocation) |
