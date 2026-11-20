# Audit: PL9q11c / PL9q12a / PL9q12 (nested candidates for the Nov 20 scored run), Nov 18 ~14:00 UTC

Auditor: fresh read-only subagent. I read `RULES.md`, then built the three deltas myself and read every code hunk
and the stock code each one calls. I read the earlier audits for context only. CPU only: no GPU, no `okc`, no edits
outside this file and `/tmp/audit-q12/`. Line numbers refer to `snap-PL9q12/python/sglang/` unless a tree is named.

## Verdicts

| Candidate | sha256 / size | Verdict | Incremental odds of an invalid run over PL9q9 + the same flags (exact-patch checks passing) |
|---|---|---|---|
| PL9q11c | d1c54d58..., 399,843 B (157 B spare) | **GO WITH RISKS** | ~3% |
| PL9q12a | f5119747..., 399,702 B (298 B spare) | **GO WITH RISKS** | ~3.5% |
| PL9q12 | 93d7ba38..., 399,796 B (204 B spare) | **GO WITH RISKS** | ~4.5% |

I found no blocker in any of the three. These odds come on top of the baseline's own risk for layout D (about 10%
per `AUDIT-PL9q9-D-2.md`). Conditions:
- PL9q12a / PL9q12: piece (g) is safe by construction (section 2.7). The rig consensus count at the dropped site is
  still queued; keep the lead's rule of dropping (g) if that count is not clean.
- PL9q12: F1 is bit-identical, and its warm-up covers every variant by construction (section 2.9). The cold ladder
  at the judge's prefill-graph cap (`queue_pl97.sh`, PGM=2048) has not run on this tree yet.
- All three: the pass-peak memory savings were measured on the stock Marlin path, which the judge never runs (the
  lead's 13:50 correction). Count them as 0 when sizing R (finding M1).

## 0. Mechanical checks (by script, `/tmp/audit-q12/`)

- `git archive 297e54fd python/sglang` into a scratch repo: each patch passes `git apply --check`, and the applied
  tree equals its `snap-*` byte for byte (`diff -rq` is empty for PL9q9, PL9q11c, PL9q12a and PL9q12). The local
  `sglang/` checkout is dirty (`muse_spark_fp4_moe.py`) and was not touched.
- **Files:** 31 / 32 / 36, all under `python/sglang/`, none under `srt/model_loader/`. Extensions are only `.py` and
  `.cuh`.
- **Diff hygiene:** there are no rename, mode, delete or binary lines. New files are mode 100644 only (12 / 12 / 14).
  The longest added line is 120 characters. The patches are ASCII only, have no trailing whitespace, and every
  touched `.py` file parses.
- **What changed between snapshots:** I compared Python files by AST with docstrings and bare strings stripped, and
  `.cuh` files by token stream after `gcc -fpreprocessed` comment stripping.
  - **9 -> 11c:** code changes only in `layernorm_sp.py` (one constant), `dflash.py`, `muse_spark.py` and
    `dflash_worker_v2.py`. 12 Python files are prose-only and 2 `.cuh` files are equal in code.
  - **11c -> 12a:** code changes only in `api_contract.py` and `environ.py` (one default). 9 files are prose-only.
  - **12a -> 12:** code changes only in F1: 2 new files, the `layernorm/__init__.py` registry entry,
    `muse_spark_layers.py` and the warm-up block in `muse_spark.py`. 6 `.cuh` and 13 `.py` files are prose-only.
  - Device code of the existing kernels is token-identical. None of them use `__LINE__` / `assert` in device code
    and there is no `-lineinfo`, so the earlier wgmma-hazard results carry over. F1 has no wgmma.

## 1. Findings, ranked

**M1 (MEDIUM, all three, memory planning, not a code defect). The pass-peak saving behind (a) + (c) is not
established for the judge.**
- Where: `layernorm_sp.py:416-418` (`_PASS_BYTES_PER_ROW = 192 * 1024`, comment "Measured: a three-part pass takes
  136 KB a row").
- The 136 KB/row and the -0.04..-0.53 GiB peak deltas come from the mq11D / mq9D recordings on `-e64b2`. That model
  has 16 local experts, so every NVFP4 layer ran stock Marlin with its 64 + 128 KiB/row caches
  (`research/b98/replays-D.txt` line 1, RESEARCH_LOG 13:37).
- The judge runs the persistent kernel with static scratch. Its per-row live peak is probably lower, which leaves
  the bound looser than intended.
- Failure scenario: R sized with a saving that does not exist. The reading is then higher than planned by up to
  0.5 GiB. This is not a crash: the bound is soft and only costs trims.
- Fix: plan with a pass-peak delta of 0 (section 3).
  - After pl97r, keep 192 KiB and replace the comment's number with the kernel-path measurement, or revert to 224.
    Both are byte-neutral.
  - A change limited to that constant and its comment needs only the identity / AST / size re-check.

**L1 (LOW-MEDIUM, all three, hang class). The drafter's multimem buffer is now built mid-run, not at the first
large prefill.**
- Where: `dflash.py:793-796`, and stock `triton_symm_mem_ag.py:497-554`.
- **When it is built:**
  - `MultimemAllGatherer._build` runs at the first eager call (it refuses under capture).
  - In PL9q9 that was the first prefill above 2,048 rows, i.e. the start of every run.
  - With 6b, SP rows bypass the gatherer. Only eager non-SP passes of 2,049-4,095 rows reach it, so the build
    happens whenever the first such pass occurs. That can be deep into a rung, with the KV pool and allocator
    cache full.
- **Why that can hang:** `_build` is a rank-local `symm_mem.empty` followed by a collective rendezvous. If one rank
  fails the allocation (`except Exception: return None`), it goes to NCCL while its peers wait in the rendezvous:
  a hang, then a crash at timeout (`AUDIT-PL9q9-D-2.md` §7).
- **Mitigation already in the patch:** the request shrank from 768 to 128 MiB. With an estimated >= 5-10 GB free
  per rank at peak, the odds are low.
- Note: a 1-user check may never trigger the build. A 4- or 32-user check very likely does.
- Fix, not required tonight: grep the 4- and 32-user check logs for "multimem all-gather disabled". A later
  version could build the buffer at load: one eager 1-row call in `DFlashWorkerV2.__init__`, collective on every
  rank.

**L2 (LOW, PL9q12 only, prose became false).** `kernels/jit/csrc/muse_spark/nvfp4_experts_launch.cuh:187`.
- The brief of `muse_spark_nvfp4_experts_forward` (the one-launch token entry) now reads "The route-row entry's sum
  in one launch ...". It is not the route-row entry; PL9q9 said "calls larger than this build takes use the
  route-row build".
- Fix (shorter): `/// \brief The same sum in one launch (num_blocks: SM count); larger calls use the route-row
  entry.`

**L3 (LOW, PL9q12 only, special-casing optics).**
- Where: `kernels/ops/communication/muse_spark_all_gather.py:35`, the comment on `_SM90_MAX_TOKENS = {4096: 512,
  8192: 64}`.
- The trim dropped "it outgrows the GEMM saving past 64 rows". The constant 64 sits between the 4-user (32) and
  16-user (128) verify sizes. Without its reason, a reviewer can read it as load tuning (the baseline audit asked
  to keep this measurement visible).
- Fix: restore the clause (about +45 B; 204 B spare).

**L4 (LOW, all three, lossless class, documented).** (b) moves the target's BF16 expert layers (0 and 61) onto
cuBLAS GEMMs with fp32 reduction for SP parts of 4,096-8,191 rows.
- Every SP part is >= 4,096 rows (`_MIN_PART_TOKENS`, SP minimum), so every SP pass now takes the by-expert path in
  those layers.
- Numerics change against PL9q9 by fp32 summation order only: pl92 measured 2-20 ppm of elements. This reaches the
  target's hidden states and KV. In pl93s the fp8 target KV absorbed every difference; the bf16 draft KV did not.
- Same rounding points and precision as stock's Triton path, and the same class the baseline accepted at >= 8,192
  rows. Not lower precision.

**L5 (LOW, all three, lost diagnostic; unreachable on the judge).** `dflash.py:863-869`.
- The pass-through also accepts a width-H tensor from a misconfigured target that captures one layer while the
  drafter expects K >= 2 features. Stock raises "feature dim mismatch"; ours silently treats the raw hidden as
  projected. Acceptance collapses, outputs stay exact.
- Fix: gate the pass-through on a flag set inside `shard_projection()` (about 60 B).

**L6 (LOW, all three, comment truthfulness).** `dflash.py:793`: "Non-SP rows only (< 4,096 or decode ...)".
- This holds only for Muse with layernorm SP at its default minimum. Other DFlash targets send every prefill row,
  and rows above 8,192 now take NCCL (slower than PL9q9 for them, not than stock).
- Fix: "Rows an SP pass did not project; more take the NCCL path, same values."

**L7 (LOW, PL9q12a / PL9q12, readability).**
- `srt/layers/muse_spark/muse_spark_expert_lending.py:216-217` (PL9q12): "Touch every peer table: peer access to a
  mapping is set up at first use, otherwise the first loan from that rank." It is ungrammatical; read as "(else at
  the first loan ...)".
- In PL9q12, several thresholds keep only "(measured)" without the numbers: `_SP_LENDING_MIN_TOKENS`,
  `_SP_SORTED_BF16_MIN_TOKENS`, `_WIDE_MIN_KEYS_PER_CTA`, `_SLIDING_CLUSTER_SIZES`. This is acceptable under
  `.claude/rules/comment-style.md` ("a measurement"), but weaker in review.

**I1 (INFO).** With DFlash, a `return_hidden_states` request receives the aux taps (stock
`logits_processor._get_hidden_states_to_store`). For SP passes these are now H-wide, projected and normed, instead
of 5H-wide raw. API-visible only for that request type; the judge's tokens are unaffected.

**I2 (INFO).** (f) only acts on `/generate`. If the harness posts `/v1/chat/completions` (the rig does,
`rig/logs/shape-snap-PL9q12a-q12cold/server.log`), it is inert: zero gain and zero risk.

## 2. Change by change

### 2.1 (a) Whole drafter fc + shard projection

`dflash.py:778-796, 856-894`; `muse_spark.py:1567, 1649-1652, 1692, 1788-1793, 1828-1829`;
`dflash_worker_v2.py:442-444`.

**Lossless: OK, draft-only.**
- `packed_taps` -> `hidden_norm(fc(shard))` per rank. `nn.Linear` with the whole bf16 weight is stock's own
  operation, and the norm is row-local.
- **Where the projected taps go:** they leave the target only through `LogitsProcessorOutput.hidden_states`. In
  DFlash v2 that tensor is consumed only by `_append_target_hidden_to_draft_kv_by_loc` -> `project_target_hidden`
  (`dflash_worker_v2.py:1932, 2411, 2990`). Lilicorr's anchor uses `ctx_hidden` after projection, and lilicorr
  drafters are quantizable, so they never take this path.
- **So:** target logits and verification are untouched. Served tokens can change only through acceptance-dependent
  batching, the same class as any drafter change.
- **`hidden_norm` is applied exactly once on every path:**
  - SP pass-through: the norm runs on the rank, and the drafter returns the rows unchanged.
  - Replicated rows, verify rows in graphs, non-SP eager passes, and SP passes before the hook is set (the target
    captures before the drafter exists): `F.linear(slice)` -> gather -> norm.
  - The non-pipelined SP exit (`muse_spark.py:1788-1793`) packs, tests `is_sharded` on the raw shard and projects
    once. A pipelined pass returns `[N, H]`, which `is_sharded` reports as not sharded, so there is no double
    projection.
- **Dimension test:** projected width H differs from raw width K*H whenever K != 1, so it cannot misfire for a
  correctly configured drafter. For misconfiguration see L5.
- **Edge cases:**
  - TP1: no gatherer, so `shard_projection()` returns None. SP does not run at TP1 anyway.
  - `num_context_features == 1`: both guards (`dflash.py:865, 892`) give stock behaviour. This fixes the PL9q11
    MEDIUM.
  - Subclass overriding `project_target_hidden` (Laguna): no gatherer, so None.
  - No drafter or another speculative worker: the hook is never set, so taps stay raw (or there are no taps).
- **Omni subclass:** `MuseSparkForConditionalGeneration` subclasses `MuseSparkTextForCausalLM`, so the `hasattr`
  install reaches it.

**Hang: OK.**
- The projection is a local GEMM plus norm inside a part's turn, before that part's single taps exchange. Each part
  makes the same number of exchanges, so the baton sequence is unchanged.
- The taps payload drops from 160 to 32 MiB per 16,384-row part (40 MiB for a 20,480 part). Both are under the
  335.5 MB outbox, so `_pulls` decides alike on every rank.
- The rows-vs-raw choice depends on flags, the config and shapes, so all ranks call the gatherer, or none do.
- `sp_active` does not touch `nn.Linear` or `RMSNorm`. `BaseFusedOp` dispatch is resolved per instance and not
  context-dependent.
- The norm kernel's compile key has symbolic M; PL9q9 already ran it at arbitrary M on the judge.
- See L1 for the moved buffer build.

**State: OK.**
- `tap_projection` is a closure over the drafter module, set once and never captured (SP passes are eager; prefill
  graphs end at 2,048 rows).
- It would go stale only if the draft model object were replaced at runtime (INFO).

**Memory:**
- Whole fc: +587,202,560 B per rank at load (640 - 80 MiB). At a fixed fraction it comes out of KV (about -70K
  tokens); at fraction +0.0040 the reading rises by about +0.55 GiB.
- The taps block at 49,152 rows falls from 3.75 to 0.75 GiB (live). The drafter-side `[N,1024]` + `[N,8192]`
  intermediates disappear for SP rows.

### 2.2 (b) By-expert BF16 path from 4,096 rows (`muse_spark.py:137, 1113-1121, 1151-1219`)

- **Scope:** only BF16 expert layers with `--layernorm-sp-lend-experts`, in eager SP passes or parts of >= 4,096
  gathered rows. Under D or two parts that is every SP pass of layers 0 and 61. NVFP4 layers at 4,096-5,119 rows
  keep `counts=None` and the stock path.
- **Finalize slices:** `step` (line 1207). Brute force over every row count from 4,096 to 131,072 gives slices in
  [2,048, 4,096] (minimum 2,048 at rows 4,097). That is inside the shape range the baseline accepted, and far above
  the `< 32`-row fallback.
- **Buffers:** `down` = max(total, 2·rows)+1 rows. Block buffers are fixed at 8,192 rows (about 320 MiB at 4,096
  rows, against 1.28 GiB for Triton; pl91 measured x0.49).
- **Uniformity:** rows are all-gathered, `read_counts` is a local host sync, and no exchange is added. The global
  `allow_bf16_reduced_precision_reduction` toggle has no hand-over inside it, so no other part's GEMM sees it.
- Lossless: see L4.

### 2.3 (c) `_PASS_BYTES_PER_ROW` 224 -> 192 KiB

- Soft bound only (`layernorm_sp.py:431-455`): more `synchronize` + `empty_cache` trims, with no exchange inside.
  The acyclic-wait argument of the earlier audits holds, so there is no hang, OOM or numerics change.
- The budget falls 10.5 -> 9.0 GiB (D) or 7.0 -> 6.0 GiB (two parts).
- The comment's measurement is from the wrong path (M1).

### 2.4 (d) Gather cap 8,192 rows (`dflash.py:793-796`)

- `recommended_max_tokens` is 49,152 (D) or 32,768 (two parts), so the cap gives 8,192 x 8,192 bf16 = 128 MiB of
  symmetric memory, against 768 / 512 MiB.
- Larger inputs take `tensor_model_parallel_all_gather`: the same bytes, decided by a rank-uniform row count.
- On the judge only non-SP rows of <= 4,095 and verify rows (<= 256) reach it.
- "Arbitrary" is truthful. For the scope of the comment see L6.

### 2.5 (e) / (h) / (j) Prose

- AST and token identity hold for every prose-only file (section 0).
- I sampled about 150 trimmed comments across 25 files (all `.cuh` hunks of `nvfp4_experts*.cuh`,
  `verify_attention.cuh` and `expert_lending.cuh`, and all Python prose hunks of PL9q9 -> PL9q12).
- **One became false:** L2.
- **One lost a reason a reviewer needs:** L3.
- **Truthfulness / readability notes:** L6, L7.
- **Cross-references still resolve:** replicas -> `muse_spark_nvfp4_experts` move rule (still documented there),
  and `kernel_global_scale` (exists).
- **One comment became more accurate:** `n_items` now matches its unconditional wait.
- Many `.cuh` comments are now telegraphic ("suspend-time hint (support warps)", "weights: read once per call"), but
  they remain readable.

### 2.6 (f) `/generate` token-id fast path (`api_contract.py:12-38`)

**The stock decoder** (`api/v1/api_types.py:1029-1045`, 938):
- A list whose first element is empty or a number is decoded flat, each element by `_expect_int`: int, not bool, no
  range check.
- Otherwise each row must be a list of such ints.
- There are no cross-field checks; `GenerateRequest(**kw)` only builds.

**The fast path:**
- It replaces `input_ids` with `[]`, in the same key position, only when every element (or every row's element) has
  exact type `int`, with rows of exact type `list`.
- Anything else goes to the stock path unchanged, so errors (bool, float, nested, None, mixed, non-list) are
  stock's own, raised at the same key order.
- Huge and negative ints are accepted by both. An empty list goes to stock. Non-dict bodies go to stock.
- It returns a new dict and never mutates the cached parsed body.

**My test:**
- 400,000 random bodies (`/tmp/audit-q12/scripts/fuzz_contract.py`, real `api_types.py` with a msgspec stub).
- Atoms include True/False, 1.0, NaN, None, 2^80, -2^70, "", [], {}, [[1]], mixed rows and non-dict bodies; key
  order is shuffled; each body is fed raw and after a JSON round trip.
- Result: **0 mismatches** in the returned error string, and 0 body mutations.

No state, memory or hang effect (host-only, pure).

### 2.7 (g) `SGLANG_SPEC_TP_SYNC` "all" -> "rng" (`environ.py:1590-1592`, stock `spec_tp_sync.py`)

**Sets.** "rng" = INIT ∪ RNG, which drops DFLASH_ACCEPT_GREEDY and the DSpark PLAN / ACCEPT_GREEDY / ACCEPT_GRAPH /
DRAFT sites.

**DFlash v2 sites per step:**

| Mode | Site | Where | Under "rng" |
|---|---|---|---|
| Greedy | DFLASH_ACCEPT_GREEDY (verify) | `dflash_worker_v2.py:2232` | dropped |
| Greedy | DFLASH_TARGET (prefill) | `:2363` | kept |
| Sampling | DFLASH_SELECTOR | `:2212-2213` | kept |
| Sampling | DFLASH_ACCEPT_SAMPLE | `:2225-2226` | kept |
| Sampling | DFLASH_TARGET | `:2363` | kept |
| Init | DFLASH_MEM | `:731` | kept |

**The dropped value is rank-identical by construction in our tree.**
- `target_predict` comes from `deferred_argmax` (stock `logits_processor.py:1103-1119`). Each rank's shard
  `(max, index)` pairs are all-gathered, then `argmax` / `gather` run over identical `[8, N, 2]` bytes.
- Otherwise it comes from `_gather_softcap_fused` (all-gather copy -> elementwise softcap) -> `torch.argmax`.
- Muse has softcap, so the multimem `_logits_gatherer` (with `skip_entry_sync`) is not on this path.
- So `target_predict` does not depend on the ranks' hidden states being equal. I confirm the lead's reading.
- **Draft tokens:** `_DflashDraftSampler` also all-gathers `(max, id)`. They were never broadcast for greedy under
  "all" either.
- **Branch choice:** depends only on replicated batch state.

**Hang:** every rank reads the same env value and drops the same collective. Plenty of collectives (verify forward,
the argmax all-gather) still separate consecutive multimem calls.

**Against upstream's merged "init":** "rng" is a superset of "init" (it keeps the RNG sites), so it is at least as
conservative. Only DFlash and DSpark use `SpecTpSync`. One WARNING line at startup ("limited to ...") is cosmetic.

### 2.8 Special-casing (all constants)

| Constant | Basis |
|---|---|
| 8,192 (gather cap) | admitted arbitrary capacity |
| 1,536 (F1 rows) | measured crossover (pl99: positive at <= 1,536, mixed at 2,048) |
| 4,096 (by-expert) | measured (x0.91 time, x0.49 peak), equal to the SP minimum |
| 192 KiB | measured, but on the wrong path (M1) |

None reads user counts, rungs, prompts or token ids. A reviewer would accept all four as general rules. See L3 for
the one comment whose loss creates special-casing optics.

### 2.9 (i) F1 JIT RMSNorm

**Source:** `rms_norm_torch_order.cuh`, `muse_spark_rms_norm.py:24-93`, `muse_spark_layers.py:30-36, 131, 147`,
warm-up `muse_spark.py:2127-2133`.

**Bit identity: plausible from source for every admitted shape, and consistent with 799 / 799 equal on the rig.**
I compared it line by line with torch 2.14.1's `layer_norm_kernel.cu` (commit 5c48869, `research/b40/ext_torch`):

| Torch side | Reference | F1 |
|---|---|---|
| `F.rms_norm` -> `_fused_rms_norm` -> `RmsNormKernelImpl` -> `LayerNormKernelImplInternal<bf16, float, true>` | layer_norm.cpp:368, .cu:1224-1243 | - |
| Vectorized path when dtypes match, N % 4 == 0, N <= 2^24 and X / Y / gamma are 8 B aligned | .cu:1162-1174 | the predicate admits only H % 512 == 0, H <= 8192, contiguous, 8 B aligned x and weight, a fresh output |
| Block (32, 4), so 128 threads with the same lane / warp mapping; thread t owns vectors t + 128k | - | same |
| `sigma2 + v*v` contracted to FMA, chunk-major | - | same |
| shfl_down own + peer at offsets 16..1 | - | same |
| Cross-warp tree (w0 + w2) + (w1 + w3) | .cu:237-254 | same |
| `/ float(N)` (IEEE: torch is built without fast-math) | - | same |
| `rsqrtf(ms + eps)`, eps as float | `compat::rsqrt` | `math::rsqrt` = `rsqrtf` (`type.cuh:79`) |
| y = bf16_rn(gamma * (rstd * x)), or bf16_rn(rstd * x) without weight; c10 BFloat16 uses `__float2bfloat16` on sm_80+ | - | same |
| JIT default flags | - | no `--use_fast_math` and no ftz (`arch.py:131-154`; F1 passes no extra flags), so denormals and division match |

**Fallback:** non-CUDA, `rows > 1536`, other widths, dtypes or alignment, and grad all go to `F.rms_norm`. The CPU
branch is unchanged. The registry entry is inventory only.

**Hang / first use: OK.**
- The warm-up runs every `MuseSpark1xRMSNorm` once on a (1, H) bf16 row before any capture
  (`base_runner._warmup`).
- The JIT key is `(H, has_weight)` (plus a process-wide PDL flag). Every serving call is a module's own forward
  with its own (H, weight), and the predicate does not depend on M. So every variant that decode / verify graphs,
  prefill graphs (`breakable` backend, no torch.compile) or eager SP shards (<= 1,536 rows a rank) can reach is
  built and loaded at warm-up.
- **PDL:** weights are loaded before `griddepcontrol.wait`, which is safe because `_frozen_weight` is precomputed in
  `post_load_weights` (`muse_spark.py:2156-2159`). Input loads and stores come after the wait.
- **Co-residency:** a PDL secondary becomes resident only after every primary CTA has triggered. So F1 adds no
  wait that could starve the persistent expert kernel's co-residency, nor the verify-attention clusters. The expert
  kernel is not PDL-launched.
- Startup cost: three or four small nvcc builds.

**State:** `cache_once` dict, filled at warm-up and only read by part threads afterwards. No buffers.

**Memory:** none beyond torch's own output tensor.

## 3. Memory: predicted reading relative to PL9q9, same layout and R

Units are the judge's GB (= GiB).

| Item | D (49,152) | Two parts (32,768) | Evidence |
|---|---|---|---|
| Whole fc paid with fraction +0.0040 | +0.55 | +0.55 | code: 560 MiB; 0.004 x 137.3 |
| Gather cap (outside torch's allocator, counts at peak) | -0.625 | -0.375 | code |
| Pass peak from 6b + 192 KiB | 0 (planning; possible -0..-1.5) | 0 (possible -0..-1.0) | M1: rig evidence invalid |
| (b) at 4,096-8,191-row parts | <= 0 | <= 0 | pl91 |
| (f), (g), F1 | 0 | 0 | code |
| **Net, every candidate** | **-0.08 (range -1.6..-0.08)** | **+0.17 (range -0.8..+0.17)** | |

Notes:
- If the fraction is not raised, subtract 0.55: the reading falls, and KV loses about 70K tokens (2.3%).
- If no 2,049-4,095-row eager pass ever occurs, the buffer is never built and D saves 0.75 instead of 0.625.
- Possible symmetric-memory rounding of the 128 MiB allocation is unverified.

With the planning baseline of -5.6..-3.3 for D at R=0 and +1.70 per row:

| R | Predicted reading (GB) |
|---|---|
| 0 | -5.7..-3.4 |
| 1 | -4.0..-1.7 |
| 2 | -2.3..+0.0 |
| 3 | -0.6..+1.7 |

- R = 3 leaves no margin against +2 at the pessimistic end. R = 2 can read above -1.0 / -1.5 in a check.
- The patch itself does not move these odds materially. R does.

## 4. Odds of an invalid run, by category

Incremental over PL9q9 with the same flags, given that the exact-patch checks pass:

| Category | PL9q11c | PL9q12a | PL9q12 |
|---|---|---|---|
| Lossless / agreement (L4: target fp32-order change in the BF16 layers) | 0.8% | 0.8% | 1.0% (F1 bit-identical; residual = untested on the H200) |
| Special-casing / readability | 0.2% | 0.2% | 0.4% (L2, L3) |
| Hang / crash (L1; new part-thread code; (g); F1 first use) | 1.5% | 2.0% | 2.5% |
| State | 0.2% | 0.2% | 0.2% |
| Memory (patch-attributable; R risk excluded) | 0.3% | 0.3% | 0.3% |
| **Total** | **~3%** | **~3.5%** | **~4.5%** |

## 5. What I could not verify

- Judge-path memory: the pass peak of 6b with the 192 KiB bound (pl97r / pl97s are queued). Symmetric-memory
  rounding of the 128 MiB buffer. Free memory per rank at the moment of the moved multimem build (L1).
- PL9q12's cold ladder at PGM=2048: queued (`research/b104/queue/queue_pl97.sh`). The 13:36 run that showed
  route_rows built while serving was PGM=640, a rig artifact.
- PL9q12a's pair test and rank-consensus count at DFLASH_ACCEPT_GREEDY: queued. The b98 pl99 soak on PL9q11c is
  still running (cold start clean; that run was PGM=640).
- F1 bit identity on an H200, and torch's FFMA contraction in SASS. I inferred both; the rig test (same image,
  H100) supports them.
- FlashInfer CuTe `rmsnorm`'s compile key (symbolic M). I relied on the PL9q11 audit, and PL9q9 already ran it at
  arbitrary M on the judge.
- Which endpoint the judge's harness posts to (decides whether (f) does anything).
- No code was run on a GPU, and nothing was compiled.

## Re-audit triggers

- Any code token beyond `_PASS_BYTES_PER_ROW` and its comment line.
- Any of these fixes: L2 / L3 / L6 are prose; L5 and the L1 load-time build are code.
- For prose-only edits: re-run `git apply` equivalence against 297e54fd, the AST / token identity check, and size
  (157 / 298 / 204 B spare).
