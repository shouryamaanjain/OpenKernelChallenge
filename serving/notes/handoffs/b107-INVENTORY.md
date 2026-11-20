# b107: byte / gain inventory of patch-PL9q12 (read-only helper, Nov 18)

Patch: `patch-PL9q12.diff`, 399,821 B, sha256 5192bda1bf1dc3cf; `git diff` of `wt-codex-q12` is byte-identical
(md5 7a9462f9...). Room left: 179 B.

**How bytes were counted** (`research/b107/attribute.py`, rerunnable from `wt-codex-q12`): every byte of the
diff (added lines, plus each file's header, hunk context and removed lines) goes to exactly one feature. Whole
files go to one feature; inside files, line ranges (kernel files by function / `#ifdef` branch, Python by
hunk / def). The column sums to 399,821 exactly. Of the total, 357,550 B are added lines and 42,271 B are
diff overhead (headers, hunk context, removed lines), carried by the feature that owns each file or hunk, so
there is no separate "plumbing" row. Ranges inside `nvfp4_experts.cuh` (K1-K4) are approximate (+-15%): that
code is interleaved. Whole-line comments + docstrings = 51,142 B of the patch (per feature: `attribute2.py`).
"L####" = line of `rig/RESEARCH_LOG.md`; "J <id>" = `rig/logs/judge-<id>.json`.

## Table 1: features of the candidate

| # | Feature (switch) | Bytes | Active under planned flags? | Gain evidence (source) | Depends on / needed by | Removable? (bytes freed) |
|---|---|---|---|---|---|---|
| K0 | Persistent NVFP4 expert kernel, core: schedule, A + W paths, combine, ptx header, launch, packing op, Marlin-replacing glue, registry (env `SGLANG_OPT_MUSE_SPARK_NVFP4_EXPERTS_KERNEL`, default True) | 115,093 (experts.cuh 67,472; ptx 17,528; ops 10,794; launch 8,049; fp4_moe 6,414; nvfp4_moe 2,938; rest 1,898) | yes, every NVFP4 layer, decode and prefill | J 40cbe1fa (16 users) x1.169 vs x1.034 of the block-size fix alone (35e46f88); scored 546c0c4b 1.2605 (memory note `okc-serving-work-state.md`:33-34) | needed by K1-K4, LEND, BF16 (gating), SP lending path | no |
| K1 | Small decode builds `rows8` (<9 tokens) / `rows32` (<=32): `A_PATH_ONLY`, `MPASS`, `EARLYARR` branches + `_variant` lines (always on) | 5,341 | yes: verify calls at 1 user (8 tokens) and 4 users (32) | none found in the serving log (ported with the kernel-track entry; the variants were never timed against `full` here) | K4's "early" replica path lives in these builds | partly: ~5.0 KB; calls <=32 tokens would run the `full` build (functional, speed unmeasured) |
| K2 | Route-row layout for calls >1,024 tokens: `nvfp4_experts_routes.cuh`, route-rows entry, route-row branches incl. X14's 16-m-tile stage and D2 block packing (always on) | 19,170 | yes: every SP pass (>=4,096 rows) and replicated prefill of 1,025-4,095 rows | B x0.820 busiest rank (L832-834); v2 x0.913-0.924 at 16K (L2037, L2064-2066); X14 x0.924 (L3400); D2 x0.75 (L937-938); J first wave -17.5% with D2 + patch-K kernels (b85da425, L1150-1153) | needed by LEND, SP passes (no other path takes >1,024 tokens) | no |
| K3 | Wide stage `run_wide` (token builds, 65-128-route passes) (always on) | 3,524 | yes: `full` build only (decode at 16-32 users, replicated prefill <=1,024 rows); route rows use `run_w` instead (`nvfp4_experts.cuh`:76, X14) | -7.3% busiest rank at prefill (L650-654), now superseded there by route rows; 256-token calls (32 users' verify) -2.8%, 8/32/128-token calls 0 (L653-654) | none | partly: ~3.3 KB if token builds take `run_w` for 65-128 (inferred: X14 measured `run_w` x0.924 vs `run_wide` only in route-row builds) |
| K4 | Decode replica rows: in-kernel moves, table, `muse_spark_expert_replicas.py`, flag `--layernorm-sp-expert-replicas` (default 0; 1-4; needs lending) | 20,813 | yes if R = 3/4 (dead weight if Nov 20 picks R = 0) | B only, slowest rank: R=2 x0.913/0.901/0.944/0.953, R=4 x0.846/0.865/0.910/0.940 at 1/4/16/32 requests (L2246-2252); est. R1 +0.65%, R2 +1.2%, R4 +2.0% score (L19); never judged; costs 1.582 GiB per row per GPU (memory note pipelined-sp, 17:02) | needs LEND flag + its first lending pass (fill), K0 token builds | yes: ~20.5 KB (small edits in fp4_moe / nvfp4_moe / hook) |
| VA0 | Verify attention, shared: `attn8` kernel, QK-norm + RoPE + FP8 KV write + gate, launcher, plan / workspace op, call site in `MuseSpark1xAttention` (env `SGLANG_OPT_MUSE_SPARK_VERIFY_ATTENTION`, default True) | 60,525 (cuh 44,075; op 8,989; muse_spark.py 6,115) | yes, every target-verify forward on FA3 | B sliding 24.7->5.0 us (1 req) .. 36.9->18.8 (32); full 38.7->21.2 .. 402->259 (L541-544); est. 1.1/1.1/2.1/3.4 ms per step at 1/4/16/32 users, ~+2.4% score (L453-458); J 724b81b5: 1-user decode p50 +20% jointly with FC (L1219-1221) | VA1, VA2 inside it; uses `qk_norm_triton_config` (renamed in WARM's file) | no (as a whole: yes, 95.8 KB, stock chain returns) |
| VA1 | `attn8w` variant (two consumer warpgroups on alternate key tiles) | 17,998 | yes: full layers when page-table width >= 3,072 keys x CTAs per request (in practice many-request verify, e.g. 16-32 users; `muse_spark_verify_attention.py`:117-142) | none found isolated (PORT_NOTES:116: "the attn8w intra-CTA merge ... was not split further"; only combined Tier A numbers) | VA0 | partly: ~17.5 KB (plan picks `attn8`; selector + one CHECK_HOST) |
| VA2 | `lean8s` variant (sliding window of exactly 2,048 keys, 16-CTA clusters) | 17,322 | yes: sliding layers while 4 x requests clusters of 16 fit one wave (~1-3 requests on 132 SMs) | Tier A `attn8` 8.9 us at B1-4 sliding (L453-457) vs lossless `lean8s` 5.0 us at B1 (L541-544): ~4-5 us x 46 sliding layers = ~0.2 ms of a 10.5 ms 1-user step -> ~+0.2% score (inferred, 1-user elasticity 0.10, L9-14) | VA0 | partly: ~17 KB (plan picks `attn8`) |
| LEND | Expert lending: `expert_lending.cuh`, ops, `muse_spark_expert_lending.py`, early route gather, flag `--layernorm-sp-lend-experts` (default False) | 37,514 | yes (flag set); passes >= 5,120 rows | J b1e617ef +6.4% at 32 users (L2218-2227); v2 B x0.796 vs v1 x0.828 (L1713-1719) | needs K0, K2, SP; needed by K4, BF16 (gate + route counts) | no |
| SP | SP prefill with rank-local Marlin-path experts on H100: gathered expert input, eager collectives between graph segments, min-tokens gate 4,096, route gather, validation (`--enable-layernorm-sp`, stock flag; new `--layernorm-sp-min-tokens` default None -> 4,096) | 19,997 | yes | J a3aa8c49 +16.8% at 16 users (L223-226) | needed by LEND, BF16, PIPE, BOUND, WARM collectives, EAGER | no |
| BF16 | BF16 experts (layers 0 / 61) by expert: cuBLAS GEMM pair per expert + gathered finalize, from 4,096 rows (gated on the lending flag) | 4,533 | yes | B x0.607 at 16K uniform; recorded routing layer 0 7.37->4.62 ms, layer 61 8.42->5.35; scratch 5.13->1.00 GiB; replay 205->21 trims (L5551-5559); 4,096 rows x0.911 (L6366-6368); est. "q9 alone +1.6-1.7%" (L19, L6122); never judged | needs LEND counts; the 160 KiB pass bound (BOUND) was calibrated with it | not in practice: 4.5 KB, but the memory bound / trims calibration assumes it |
| PIPE | Pipelined passes + pull exchanges: `layernorm_sp_pipeline.py`, part cuts, CUDA IPC outboxes, partial sums produced in the outbox (D12, ~0.96 KB), IPC timing gate + load line (~1.95 KB), collective fallback (~0.59 KB) (flags `--layernorm-sp-pipeline-part-tokens` default None, `--layernorm-sp-pipeline-pull` default False) | 35,831 | yes (both set) | J 20b00bdf +10.8% at 32 users with 32K passes (L4245-4251); in-outbox sums expected -3..-5%, not seen (PL9q1 x2.517 vs PL5 x2.588 at 32 users, confounded by trims, L5847-5853) | needs SP; STAG inside | no |
| STAG | Staggered admission of parts (`_admitted`) | 415 | only with >2 parts (49,152-row passes = 3 parts); dead with 32,768 (2 parts) | twin +1.1%; sim 6.17 vs 6.46 ms with four parts (`research/b100/win-inventory.md` D13; L3929-3936) | PIPE | yes: ~0.35 KB |
| BOUND | Pass memory bound + trims, 160 KiB a row (always on in SP passes) | 1,990 | yes | validity: PL5 without it read +13.5 GB (e9e77289), PL9q1 with it -6.8 GB (04114142); trims cost ~1.5-2% of a pass (L5847-5853) | SP | no (rule) |
| F1 | JIT RMSNorm, bit-identical, rows <= 1,536 (+ its load-time warm-up) | 14,506 | yes in decode/verify; NOT in eager SP passes of layout D (2,048 rows a rank > 1,536; `research/b104/REPORT-PL9q12.md`) | TP1 census of this tree: -5.3 us per layer, -49 us per step (L6795-6805); judge bracket +0.07..+1.1%, counted +0.5% EV (L6805; L6761-6774) | none | yes: ~14.5 KB (self-contained) |
| GEN | `/generate` contract fast path (always on) | 1,508 | only if the harness posts to `/generate` (unknown; RULES.md:82 names `bench_serving --backend sglang`) | B 80K ids 8.64 -> 0.85 ms (b104 report); <= +1.0% only if `/generate` (L6408-6420; supersedes "~+0.2%", L1413-1415) | none | yes: 1.5 KB |
| SYNC | `SGLANG_SPEC_TP_SYNC` default "rng" (stock "all") | 936 | yes | 40-80 us of a 10.5-30 ms step = ~+0.14% (L6387-6390); validation L6635-6649, L6697-6706 | none | yes: ~0.9 KB (one line + 2 comment lines minimal ~0.2 KB) |
| FC | Split DFlash fc over TP ranks (upstream #45895) (env `SGLANG_OPT_DFLASH_SPLIT_FC`, default True) | 4,062 | yes | predicted +1.9% (L598-604); judged only jointly with VA (724b81b5); static memory -0.55 GiB (L6430-6438) | needed by 6B, GC | no (6B / GC depend; memory) |
| GC | Drafter gatherer capped at 8,192 rows | 221 | yes (load-time buffer) | memory -0.63 GiB (L6489-6493); no speed effect | FC | yes, but 0.2 KB frees nothing useful |
| 6B | Drafter projection of SP taps on each rank before the gather | 2,245 | yes | speed +0.3..0.45% (L5729-5733); memory: net -1.6 GB with D under the bound (L5750-5760), live peak of a D pass -3.25 GiB (L6669); with bound 160: D -3.0..-3.26 GiB, two parts -4.0 GiB (memory note 15:50) = the room for replica rows | FC; funds K4's memory | yes: 2.2 KB, but costs ~1 replica row of memory |
| C5 | Hopper column-split pooler / unpooler (upstream #45015 + `_SM90_MAX_TOKENS` caps) (always on) | 4,395 | yes, decode / small passes | helper on 8xH200 dummy weights: decode step -7.0/-8.1/-5.3/-4.6% at batch 1/4/16/32 (memory `okc-serving-work-state.md`:55); judge only inside patch-B (3a88d2c6) | none | yes: 4.4 KB |
| C4 | Decode reorder: router branch first, pre-expert norm before the join (always on) | 2,241 | yes | R1 step 8,081 -> 8,052 us (-0.36%) (L718-721); "0-0.4 ms per step on a real rank" unmeasured | LEND's early route gather sits on the moved router block | partly |
| WARM | Load-time warm-ups: routing JIT both shapes, qk-norm Triton variants, eager collectives at two sizes (always on) | 6,487 | yes | hardening only: multi-rank rig cold ladder 577 vs 871 s (L2603-2607; rig timing is functional only) | SP (collectives warm-up) | technically 6.5 KB; it guards first-use compiles beside collectives (Nov 16 hang lead) |
| GRAPH | Capture fixes: gc disabled during capture, capture inputs kept (always on) | 2,307 | yes | stability, none measured (`research/b100/win-inventory.md` F4) | VA (capture inputs) | technically 2.3 KB |
| EAGER | `CUDA_MODULE_LOADING=EAGER` under SP | 847 | yes | hardening; costs ~1.9-2.1 GiB per rank (L6430-6438); lazy-load deadlock lead (L2523-2530) | SP | technically 0.85 KB (frees ~2 GiB, HIGH hang risk per L6436) |
| | **Sum** | **399,821** | | | | |

**Flags the patch adds** (all `fields/parallel.py`, validated in `layernorm_sp_hook.py`): `--layernorm-sp-min-tokens`
(default None = 4,096 with Marlin; NOT in the planned list, so only its field / help / plumbing is unused, ~0.5 KB:
`parallel.py` 307 B + `field_order` + 5 init lines; the 4,096 gate itself runs); `--layernorm-sp-pipeline-part-tokens`
(None; planned 16384); `--layernorm-sp-pipeline-pull` (False; planned); `--layernorm-sp-lend-experts` (False; planned);
`--layernorm-sp-expert-replicas` (0; planned 3/4). Env defaults: the three `SGLANG_OPT_*` above (True),
`SGLANG_SPEC_TP_SYNC` "rng", `CUDA_MODULE_LOADING` setdefault EAGER under SP. **Dead weight under the planned flags:
no whole feature** (verified: every flag above is set, or its default path is the one used). Conditional dead weight:
K4 if R = 0 (20.8 KB); STAG with 32,768-row passes (0.4 KB); F1 inside layout-D SP passes (decode use stays); the
pipeline's collective fallback (`_exchange`, 0.59 KB) runs only if the IPC timing gate fails or a payload exceeds the
outbox (none does: capacity = 2 x (part + 4,096) rows x hidden); GEN unless the harness uses `/generate`.

**Debug / logging / measurement aids (cross-cutting, already inside the rows above):** IPC exchange timing at load +
50 GB/s usability gate + its `logger.info` line + `_min_over_ranks` = 1,948 B (PIPE; the gate is functional, the line is
what L4257 read on the judge); 4 logger statements 452 B; 24 `CHECK_HOST` / `RuntimeCheck` statements 2,995 B; 13 `raise
ValueError/RuntimeError` messages 2,785 B (mostly flag validation); 16 `static_assert` 1,553 B; 5 Python `assert` 166 B.
No timed warm-up lines remain (removed in PL3 / PL6b, L3540-3541, L3760-3761). Comments + docstrings per feature:
K0 14.6 KB, LEND 6.5, VA0 5.9, PIPE 5.4, K4 4.6, F1 2.7, K2 2.3, SP 1.7, rest < 1.1 each (51.1 KB total; two prose
passes already done in b104).

## Table 2: built and measured, NOT in the candidate

| Piece | (a) Bytes it would add | (b) Gain, source | (c) Why out | (d) Code |
|---|---|---|---|---|
| Unread work, first-turn prefill (skip layer-61 FFN for unread rows; draft context only for window rows) **NEEDS THE USER'S GO-AHEAD** | wt-pl9r: +13,997 B over PL9q3 (5 files: dflash_worker 5,548, radix_cache 3,245, schedule_batch 2,238, muse_spark 2,051, layernorm_sp 915); wt-pl9s: +17,005 B (muse_spark 5,059) | est. +2.1% score (built pieces), +2.7% with the attention part (L5165-5172); technical ~55% (L22); target KV / answers identical, draft pool within one bf16 step (L5653-5672) | RULES.md "skipped work beyond stock": user never answered; also a 14 KB diet + BF16 merge (L22, L6470-6474) | `wt-pl9r`, `wt-pl9s` (staged: `git diff --cached`), `research/b94/pl9r-delta-0.diff` |
| Halves for one-part passes | +306 B (`layernorm_sp.py` only; PL9q10 vs PL9q9) | +1.5..2% only if the judge's host cost per part-layer <= ~1.5 ms; estimate 2.4-4.1 ms, ~15% odds (L23, L4934-4941) | host-cost gate; built and validated (L5632-5637), not used | `patch-PL9q10.diff` c2714a38, `wt-pl9q10`, `snap-PL9q10` |
| Replicated o_proj | +6,246 B (PL8a - PL8b) | J e4fc66f2 +2.2% at 32 users over S2, at mem-fraction 0.78 (L2277-2283), before pipelining | +7.3 GB per GPU (cap), "mostly redundant in pipelined passes", bytes (L3855-3860) | `patch-PL8a.diff`, `snap-PL8a`, patch-U / X12 |
| Router kernel (plain BF16, wt-proj) | ~14,000 B (kernel 9,081, op 2,822, registry 625, hooks; b88) | B 8.9->6.2 us at 8 tokens, 14.1->7.7 at 32 (L4835-4839); score +0.3..0.4% with the BF16 path only (L6356-6358, supersedes "+0.5..1%" of L4840); at TP1 the pooler branch, not the router, is critical (L6795-6805) | not bit-identical (fp32 sum order), TF32 path on H200 unverified, bytes | `wt-proj` (staged), `patch-PROJ1.diff` 403,445 B, `research/b88/REPORT.md` |
| Plain-BF16 QKV / o_proj decode kernels | (part of wt-proj, not in PROJ1) | B no gain: QKV 15.7 vs 15.4 us, o_proj 6.3 vs 7.1 (L4835-4836) | no gain | `wt-proj`, `research/b88` |
| Online EPLB (swap rebalancer) | ~19,000 B (V9: eplb/* 15,967, exec_ 1,534, parallel_hook 908, omni 608) | J 407a8f9c +1.2% at 32 users (L1097-1099) | superseded by lending (lending refuses `--enable-eplb`), wiring removed W3 / X12 (L2652-2655) | `patch-V9.diff`, `wt-eplb` |
| Static expert placement | patch-H (237,970 B total; own share not separated) | J ebd2054a +2.2% at 16 users (L194-200) | rules: fitted to the workload (L264-268) | `patch-H.diff`, `wt-place` |
| Host-tier run-copy backport | +2,081 B (`staged_write_back.cuh`) | R1 74K first-turn TTFT 3.20 -> 2.41 s (memory note prefill-kv) | host tier is off in the planned flags | `patch-PL9q1.diff` |
| Tokenization caches (text path; chat decode skip) | patch-C 3,662 B / patch-G 11,269 B; patch-D 4,321 B | local 178 -> 32 ms; J 36f9c614, 86cd9595, 6bbfc56f: no change (L65-70) | harness sends token ids | `patch-C/G.diff`, `patch-D.diff`, `wt-tok` |
| Lookup extension, 16-token blocks | 19,377 B (`patch-lookup.diff`) | J 601752ab x0.991 (loss) (memory `okc-serving-work-state.md`:32) | judge loss | `patch-lookup.diff`, `wt-lookup` |
| Pulled qkv gather (CE1-CE5) | ~15.4 KB (CE5 - X14, includes CE4/CE5 load lines; inferred) | never judged; real-like pair FAILED, unresolved (L3261-3265, L3418-3427) | superseded by the pipelined pass (L3502, L3540) | `patch-CE5.diff`, `snap-CE5`, `wt-ce` |
| PL10a (every eager exchange pulled) | ~+0.4 KB (inferred from patch sizes) | hypothesis refuted by J load lines of 20b00bdf (L4254-4261) | no gain | `patch-PL10a.diff`, `snap-PL10a` |
| Pipelined sub-collectives (patch-P/Q/R); SP inside graphs (patch-I/J) | not separated | J 2a1c4831 -0.7% (L2198-2208); J 53d74fae -0.1% (L1090-1096) | no gain | `patch-R.diff`, `patch-J.diff` |
| Marlin block-size fix | 2,252 B (`patch.diff`) | J 35e46f88 x1.034 at 16 users | superseded: no NVFP4 layer runs Marlin (L479-480) | `patch.diff` |
| Built, exact, no gain (kernel) | n/a | combine redesign (L2505), per-warp combine (L1071), epilogue overlap (L1014), no-drain stage +16% slower (L656-657), BF16 slices x1.10-1.42 (L5246-5252) | measured no gain | rig / research trees |
| Not built, sized only | - | lookup instead of the draft on matched steps ~+1% for 6-10 KB (L3402 table; two-candidate oracle "+14%" never costed, L6995-6996); 6-bit FP8-scale recoding -2.8% decode weight stream, -1.5 GB/GPU (L3402); all-reduce cap above 16 MB +0.2-0.5% (L4721-4724); F2 fused attention all-reduce +0.1% (win-inventory C7) | not built | - |

## Closing lines (gain per byte; inferred where marked)

- Worst gain per byte among removable features: (1) **VA1 `attn8w`**: 18.0 KB, no isolated gain found, frees ~17.5 KB;
  (2) **VA2 `lean8s`**: 17.3 KB for ~+0.2% (inferred, 1-3 requests only), ~0.012%/KB, frees ~17 KB; (3) **F1**: 14.5 KB
  for +0.5% EV (+0.07..+1.1%), 0.034%/KB, frees 14.5 KB. Next: K1 rows8/rows32 (5.3 KB, no serving number), K3
  wide stage (3.5 KB, -2.8% of 256-token calls). Zero-gain plumbing: min-tokens flag ~0.5 KB, collective fallback 0.6 KB.
- Best gain per byte among excluded pieces: (1) **halves (PL9q10)**: 0.3 KB for +1.5..2% at ~15% odds (EV ~+0.25%,
  ~0.8%/KB); (2) **replicated o_proj**: 6.2 KB for +2.2% judged (0.35%/KB) but +7.3 GB/GPU and pre-pipeline;
  (3) **unread work (wt-pl9r)**: 14.0 KB for +2.1% est. at ~55% (0.15%/KB nominal), needs the user's go-ahead.
