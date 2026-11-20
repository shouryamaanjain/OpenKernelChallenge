# Lessons (technical notes kept during the work)

One section per lesson, written as they were learned (Oct 25 - Nov 5). Later sections sometimes correct earlier ones;
RESEARCH.md has the full measurements.

## acquire-l1-invalidate

*ld.acquire.gpu / fence.acquire.gpu / __threadfence() emit CCTL.IVALL (whole-L1 invalidate) on sm_90a; ld.relaxed.gpu
does not*

SASS check (Nov 2, nvcc sm_90a): `ld.acquire.gpu` = LDG.E.STRONG.GPU + CCTL.IVALL; `fence.acquire.gpu` after a relaxed
load = the same; `__threadfence()` = MEMBAR.SC.GPU + ERRBAR + CGAERRBAR + CCTL.IVALL; `ld.relaxed.gpu` =
LDG.E.STRONG.GPU only. Every GPU-scope acquire wipes the SM's whole L1 (all warps' cached lines).

*How to apply:* polls that only gate TMA (async proxy) work need no acquire L1 effects, but any L1-cached global data (x
rows via __ldg / ld.ca) is lost after an acquire on the same SM; prefer relaxed polls + data validation where L1 reuse
matters. The shipped A-only builds (b8/b32) contain no CCTL.IVALL, so this is NOT why A-path B-row reloads miss L1 (see
phase1-b-loads). The external W kernel polls doneAs/xready/barrier with ld.acquire.gpu.

## code-footprint

*Instruction footprint is a first-order cost on the H200 judge: shrinking executed/compiled SASS gave +13.7% d1, +9.7%
v1 with bitwise-identical math (v134c 2.2978)*

Measured Oct 28 (sub_v134c.py, scored 3ef1f02e: 2.2978 vs 2.2189 for v128). The bs<=8 build with every W path compiled
out (12,016 -> 4,512 SASS instructions) plus non-unrolled start-up loops: d1 29.6 -> 25.9 us, v1 72.1 -> 62.0 us on the
H200; only ~2-3 us of that is start-up cold fetch (lab 'cc' analyzer), so i-cache misses throughout the kernel (phase
switches, epilogues) cost too. H100 gains were ~3x smaller (H100 understates it).

*Why:* cold instruction fetch after the judge's L2 flush, and i-cache misses that queue behind the SM's in-flight TMA
bytes, were the hidden overhead behind many "unexplained" stalls (phase-1 first item, cold W units per CTA).

Follow-ups (same day): per-batch-size A-only builds win even when they cost extra DRAM bytes: MPASS (experts with T > 8
tokens as ceil(T/8) passes of A units, no W code, 4.5K instr) beat the W32 build on judge d32 (1.66x vs 1.63x) although
the median bs-32 rep needs one extra pass; A16R (A16 units, both B halves in registers, +1.7K instr) LOST (d32 1.60x).
Re-testing old flags on the compact builds found NOCNT -1..-1.6% (was neutral on the big binary); ALLT still loses. Best
scored: v138 2.3473 (2.3214 on its first run; identical builds vary +-1.5% per shape).

*How to apply:* treat SASS size and executed footprint as a performance metric (tools/sassfunc.py per function); compile
per-batch-size builds with unneeded paths removed (#ifdef / constexpr), avoid unrolling cold loops, keep one copy of big
functions. Verify bitwise identity with tools/xbitfile.py. Related: cold-code-fifo, code-placement-cold-fetch,
cold-w-code, h100-vs-h200-proxy.

Nov 2 (APAIR, grid-80 emulation): ANY addition to the A consumer's run loop costs 5-10% (a test_wait probe + vote +9%, a
second paired loop body +4-6% even when it removes per-unit work); keep the A run loop's code exactly minimal.

## code-placement-cold-fetch

*Duplicated/far-placed hot code costs microseconds: cold instruction fetches queue behind the weight stream*

In the 186 KB persistent MoE kernel, a second copy of the consumer A-unit loop (consumer_allt, sub_v115 ALLT first try)
was placed by ptxas ~143 KB into the binary; its first unit took ~8 us instead of ~1.5 us (H100), because its cold
instruction lines are fetched behind the SM's in-flight weight TMA bytes, several round trips in a row. The original
consumer's A code sits ~12 KB after the setmaxnreg point and does not pay this.

*Why:* a "specialized fast path" duplicated the hottest loop and looked fine in ptxas (no spills) but lost 8 us. *How to
apply:* add special cases as runtime branches inside the existing hot code (one copy), not as new inlined copies; check
HMMA/loop placement with cuobjdump -sass when a variant's first unit is slow. Related: sm-response-queue.

## cold-code-fifo

*Cold instruction fetch is cheap before any weight TMA is in flight and costs several us after; ~64-96 KB of code stays
warm per SM*

Measured on the local H100 with bench/ifetch.py and bench/icap.py (Oct 27), all 132 SMs running:
- With no TMA in flight, cold straight-line code costs only ~0.26 us over warm execution, even for 32 KB.
- With 72 / 144 KB of TMA per SM in flight, the same cold code takes +2.5 / +4.9 us. The fetches wait in the SM's
  response FIFO behind the weight bytes, just like data loads.
- Code executed once stays warm up to roughly 64-96 KB per SM; beyond that, the second pass misses again.

*Why:* the kernel's 5-10 us startup comes from cold role code (producer, loader, consumer A loop, reducer) whose fetches
start after the first weight TMAs and queue behind them. On the H100 d1 trace the producer enters 2.3 us after the role
dispatch, and the loader's first descriptor lands at 6.9 us, which gated slot 0's full barrier.

*How to apply:* for startup work, fetch (execute) hot code before the weight burst, or keep the burst small until the
code is warm. Take the loader off the first slots' barriers (EARLYARR in sub_v122). Judge it on H200 traces
(tools/mkft.py + the lab "ft" line) rather than the H100. Related: sm-response-queue, code-placement-cold-fetch.

## cold-tail-code

*Code that runs once per call at the END of a kernel (W-path final pass) is fetched cold from DRAM after the judge's L2
flush; FWARM (dry run by CTAs waiting at the grid barrier) won ~1% on bs128/256*

Oct 31: the external W kernel's final pass (after the grid barrier) took 2.1-2.6 us for its first token's pass 1 cold vs
0.5-1.2 us warm (H100 stamps); a data-only touch did not help, re-running the code did: instruction fetch. FWARM
(var/ext/ext_alygg77_full0_m_fwarm.py, -DOKC_FWARM=K): CTAs that are not among the last K barrier arrivals run the
zeroing + final pass once dry (same instructions via a `#pragma unroll 1` pass loop, stores predicated off) while they
wait. H200: -0.77% (K=4) .. -1.04% (K=64) on the W routings; scored v180f 2.4355 (best).

*Why:* after the weight stream ends, L2-resident code is cheap to fetch, but code never executed this call comes from
DRAM with serialized misses; idle CTAs can pull it into L2 for the late ones at no critical-path cost.

*How to apply:* look for once-per-call code with an idle window before it. It did NOT work where no idle window exists
(A-path combine: CWARM neutral on H200, AWARM worse locally) and code-size halving (RTPB) lost. Mid-kernel cold code
queues behind in-flight weight bytes (~2 us per miss chain) and cannot be fixed by L2 warming. Related: cold-code-fifo,
code-footprint, startup-lessons.

## cold-w-code

*First run of each W token variant per CTA pays cold code (stage 0 ~8-10K cycles, epilogue 4-10 us on H100); layout
changes move unrelated shapes 1-4%*

Measured Oct 27 (sub_v129 -DMOE_WU, tools/wutrace.py, lab 'wu' analyzer): each run_w<NV> variant's first execution in a
CTA fetches its loop + epilogue code behind the in-flight weights: stage 0 compute 7.9-10.2K cycles (normal ~1.1K),
W13/W2 epilogue 4-10 us (0.5-1 us when warm). W2ST (staged coalesced W2 stores) did not help: cold code, not stores.
WBLK (contiguous W blocks per CTA, same expert in both phases) makes W units 3-22% faster but lost 1-4% overall on the
H100 (cost-model error concentration + layout).

*Why:* the H200's W-unit item times (~5 us above 32 x stage time) and the end-of-phase lateness of W-holding CTAs are
partly this per-CTA-per-variant cold cost, which the per-unit W cost model (WC16..WC64) cannot represent.

*How to apply:* when judging W-path changes, look at per-class W-unit times AND end imbalance; a fixed
per-CTA-per-variant cost term or fewer variants per CTA are the candidate levers. Any code change shifts layout by
+-0.3-0.6% on H200 (+-1-4% on H100), so small A/B differences are noise. Related: cold-code-fifo,
code-placement-cold-fetch, decode-limits.

Nov 2 (scratch/icache_probe.py, v248): replaying our graph right before the timed replay (warm i-caches, L2 still
flushed) vs SGLang's (cold) changes nothing on the W path (native bs32/128/256 -1.5/+1.0/-1.2%, grid 80 -0.2/+0.3/0.0%)
although the W kernel is 370 KB of SASS: per-CTA cold code is not a W-path lever any more. D1K bs1: +0.86 us cold.

## d1k-consumer-bound-h200

*H200 D1K bound (D1_NOMMA) says its MMAs cost 2.3 of 18.6 us at E=2 — d1 is consumer-bound; per-E rule NSTAT 9 at E>=3
wins (+0.7-1% d1), PERM is noise*

Nov 3 night, H200 paired D1K labs (sub_d1ab11 / sub_d1ab22, 300 reps): D1_NOMMA (consumer skips its MMAs, wrong results)
is x1.139 / 1.111 / 1.094 at E=2/3/4 -> the HMMA work costs ~2.3 us of 18.6 at E=2. D1K is consumer-bound on the H200; a
deeper ring (DEPTH=3) is neutral, pairing (q5d3) loses 3.8%, NCW16 loses at E=2. Per-E matters: NSTAT=9 helps E>=3
(+1.2..+2.8%) but loses at E=2 (-0.6%: at E=2 the 11.6 units per CTA make all of phase 0 static). Runtime per-E rule
(tools/patch_d1rt.py, D1_RTE=2, NSTAT 2 / NSTATHI 9) = +0.7..+1.0% d1 at E=2/3/4 vs v296's D1K (sub_d1ab26, Nov 4); PERM
at E=2 (+1.4% in one lab, x1.002 in the next) is noise. Read the E=2 row: the judge's mean ratio is dominated by E=2
replays.

*Why:* the biggest d1 lever left is a cheaper per-word dot product (m16n8k16 HMMA wastes 7/8 of N at bs 1 and serializes
with the decode), not bandwidth.

*How to apply:* judge D1K knobs by the E=2 row; keep D1K labs to <= 4 variants (6 exceeded prepare's 300 s on the H200).
Related: judge-score-mean-ratio, d1k-paired-only, decode-limits, d1k-csc.

## d1k-csc

*D1K with compressed scales (D1_CSC, expander warp) is correct but +4.5..+5% under grid-80 (H200-like) emulation; D1K is
consumer-bound there, like the A path's CSC on the H200*

Nov 2: dev/d1k.py has D1_CSC (default off): 35072-B units in the A path's CSC layout, one expander warp (port of CSCL
csc_expand) rebuilds the 4 KB of scale bytes per unit in place, consumers wait on a per-slot "expanded" barrier. Correct
(120/120). Timing (120 reps x 2): native E=2/3/4 -1.0 / -1.7 / ~0%, grid 80 +4.5 / +4.5 / +5.2%. The timing-only bound
D1_TMACUT (just 35072-B TMAs) was -4% native and 0% under grid 80.

*Why:* under H200-like per-SM bandwidth D1K's consumers (decode + HMMA + per-unit protocol) set the pace, so the
expander's issue slots on their SM cost more than 4.9% fewer bytes save; same verdict as the A path's CSC (lab145: d1
+6%, J8 +7% on the real H200).

*How to apply:* do not port byte-saving schemes that add per-unit work to D1K or the A path; on the H200 only
consumer-side instruction cuts or overlap help them. Related: scale-compression, decode-limits, h200-emulation-grid.

## d1k-lean-kernel

*A clean dedicated bs-1 kernel (D1K, dev/d1k.py) only reaches parity with the tuned A path; its unexplained ~5% per-unit
gap under grid-80 emulation*

Nov 1 (00:00-03:30 UTC): built D1K from scratch (dynamic unit queue + static prefix, aux-warp phase-1 B prefetch into a
ring of shared buffers per K half, dedicated reducer warp, distributed combine with per-W2-m-tile ssp partials).
Same-process A/B vs v180f: native H100 0.98-1.01, grid-80 emulation 0.95-1.0 (per-expert slope ~5-6% higher, fixed part
~2 us lower). The per-unit gap survived every probe (claims, depth, ring, order, reducers, waits, smem footprint,
register caps; inner-loop SASS identical). sub_lab162 (H200 lab, d1 -> D1K, bs 17-32 -> external) decides.

*Why:* a lean rewrite looked like the way to cut the A path's fixed costs, but the tuned base already sits near what a
clean design gets; gains of a rewrite are at most a few % on d1 unless the per-unit gap is understood.

*How to apply:* don't extend D1K to bs <= 32 (D8K/D32K) before the H200 lab shows D1K winning; a ~5% per-unit loss would
eat the transition savings on larger shapes. Pitfalls hit: last-arriver reductions pace the CTA (use a reducer warp);
aux-warp triggers must not depend on completions the consumers are blocked behind; un-batched load loops in helper warps
serialize round trips. Related: sm-issue-bound, per-us-leverage. Nov 1 H200: lab162 paired 1.027 but lab167 1.0006 (same
design): mean of 5 vs 7 same-day runs d1 3.241 vs 3.200 (+1.3%). Shipped in v220/v221 (2.4405). PPOLL (pipelined combine
polls) -1.6..-2%, ENDX/ENDD neutral.

## d1k-paired-only

*D1K A/B must use the paired lab (tools/mkd1ab.py); sequential dev/d1k_test runs differ by their fixed-cost estimate
(4.96 vs 5.60 us) and weight placement*

Nov 3: D1_SUB4 looked -1.7..-3.4% faster in two sequential dev/d1k_test runs (E=2 20.99 vs 21.73 us), but the subtracted
"fixed cost" differed (5.60 vs 4.96 us): raw times were within 0.1 us. The paired lab (tools/mkd1ab.py, shared weights,
interleaved reps, one fixed-cost estimate) said x0.9845 (SUB4 1.5% SLOWER).

*Why:* each d1k_test process measures its own empty-graph fixed cost (+-0.6 us) and allocates its own weights (placement
+-0.4-1.9%), which is bigger than most D1K effects.

*How to apply:* never decide a D1K change from two d1k_test runs; use mkd1ab (runlab_local under flock; D1AB_GRID=80 for
H200 emulation). Use d1k_test only for correctness (--check) and traces. Related: stack-frame-confounder,
local-judge-replica.

Nov 3 update: D1K knobs re-swept on the SSPR base (null-controlled, native + grid 80): ENDX > 2, DEPTH 3, DEPTH0 3,
NSTAT 4-8, COMB1 all neutral-or-worse under grid 80; D1_PAIR (two-unit items, 16 warps, NSLOT 5) +0.8% grid 80 (E>=3
+1.8..+3.1%), loses natively. H200 lab sub_d1ab11 decides.

## d1k-pairseq

*D1K two-unit items with 16 consumer warps decoded sequentially (D1_PAIR + D1_PAIRSEQ, NSLOT 5, DEPTH 3) = +2.6% under
grid 80, -3.8% native; A-path version dead; H200 verdict sub_d1ab11 (Nov 4)*

tools/patch_d1pair.py adds D1_PAIR (items of two consecutive queue units, same expert / kind), D1_PAIRSEQ (unit A's math
as soon as it lands, then B's: same stage_mma twice, shared B fragments, one post / claim / reducer pass per item),
D1_NSTAT (static entries per CTA) and D1_BPIPE (aux warp's phase-1 B polls pipelined, two sets in flight). Local
(null-controlled mkd1ab, 300 reps): q5d3 = NCW16 + PAIR + PAIRSEQ + NSLOT 5 + DEPTH 3 grid 80 +2.5..+2.75% (E=2 +1.5,
E=3 +3.4, E=4 +5%), native -3.8%; interleaved stage_mma2 only +0.9%; NSLOT 4 with pairs -10% (stream starves); BPIPE
+1.0..1.2% g80 on the unpaired build, 0 on q5d3; D1_NOMMA (no decode) bound +7.5% native / +13% g80. A-path APAIRSEQ
(judge_local g80) +0.7 / +1.8% WORSE: pairing helps only D1K.

*Why:* 4 consumer warps per SMSP without halving the per-item work; the H100 at 132 SMs is DRAM-bound so only grid-80
emulation shows the consumer-side gain.

*How to apply:* scored v290 (= v289 + q5d3) and v292 (= v289 + BPIPE) Nov 3 evening; trust sub_d1ab11 (H200 paired,
nomma bound included) over single runs. E=2's remaining critical chain = the last expert's B half 1 behind in-flight
weights. Related: hot-line-placement, d1k-paired-only, h200-emulation-grid.

Update 15:17: D1_BPIPE (pipelined phase-1 B polls) on the NCW16 + PMAX 16 base is better: grid 80 +3.6..+3.9% (bp32
best), native +0.6..-0.1% -> sub_v294 (v287 + BPIPE 256) scored Nov 3 evening; prefer BPIPE over pairing.

## d8k-and-duplicates

*Nov 4 night: D8K (D1K with all 8 tokens as MMA columns) correct but H200 bs8 -1.1% vs A path (bs4 +1.6%); okc rejects
identical-code resubmissions as 'duplicate'*

- D8K (dev/d8k/d8k.py, test scratch/d8k_test.py, lab tools/mkd8ab.py): D1K generalized to bs 2..8 -- phase-0 B = x of
  all M tokens in registers (loaded before routing), phase-1 B = the expert's routed inter rows in an 8-row smem ring
  filled by the aux warp, per-route inter/zbuf/ssp, per-token combine on consumer warps. Correct (42/42 vs reference, bs
  2-8, consecutive calls). Bug found with the D8_WD watchdog (pinned-host debug + __trap): only lane 0 loads the
  generation counter -- broadcast it before any lane computes the parity. H200 lab d8ab1: bs8 x0.9887 (D8K 1.1% slower),
  bs4 x1.0158 (1.6% faster); local native -0.8% / grid 80 -3.2% at bs8. Dead for the scored v1 (bs8).
- okc deduplicates identical submissions: re-running already-scored code returns status 'duplicate' (not run, not
  counted). Only genuinely different code gets a new scored run.
- Nov 4 23:00 config-variant scored runs on v338 (RWARM re-applied via tools/patch_rwarm.py, DQ1_PER_CTA 2, FXPF2=3, D1K
  NSLOT 5 / NRED 2 / PFW2, APFW2, and combos): first results 2.4718 / 2.4671 / 2.4928 / 2.5104 (RWARM+DQ1 2) / 2.4740 --
  all within run noise of v338's ~2.49-2.50.

*Why:* do not rebuild D8K for bs8; the judge rejects byte-identical resubmissions as duplicates. *How to apply:* for bs <= 4
nearby shapes D8K might help, but only scored shapes count. Related: d1k-consumer-bound-h200, nov4-evening-wins,
judge-score-mean-ratio.

## decode-limits

*FP4 decode and A/W loop compute limits are exhausted; do not re-try decode micro-tuning or more consumer warps*

Measured repeatedly (Parts 5-11 and again Oct 27 evening, H100 benches bench/pipes*.py, aloop*.py, decode*.py):
- ALU-pipe ops (LOP3, SHF, PRMT) issue at ~2 cycles per warp-instruction; HMUL2 / IMAD.SHL ~1; IMAD.WIDE / IMAD.HI ~4.
  ptxas already balances plain shifts (IMAD.SHL vs SHF) and bf16 multiplies (HMUL2 vs HFMA2.MMA) across pipes.
- Every alternative bit layout that trades funnel shifts for 64-bit products is SLOWER (real A loop 21.7 -> 25.5
  cycles/warp-word). No left-shift-only layout exists (4th nibble group needs wrap-around).
- Real A loop (stage_mma) in isolation: 21.7 cycles/warp-word = 785 ns per 36 KB unit at 1.77 GHz; 4 warps/SMSP only
  20.7. So 16 consumer warps are not a lever for A (and only ~5% for W in the replica).
- RS wgmma has a ~20-cycle floor per m64nNk16 per SMSP (A delivery from registers): W stage compute ~1000 cycles at N32
  regardless of pipelining tricks (ping-pong, pipelined release, pair stages all lost in-kernel).

- Nov 1 bench (scratch/aipc7.py): 16 warps x PAIRED m-tiles (2 x 16 rows x 256 K per warp item, same 32 words as
  production) 1363 vs 8 warps 1518 cycles per unit (-10%); 16 warps half-K 1393 (-8%); 8 warps paired 1490 (-2%). The
  only loop-level lever left is warps per SMSP with per-item work kept constant (NCW16 + paired items).
- Natural K order instead of KPERM3 in the W path costs 4x the scale conversions (16 vs 4 PRMT+IMAD per lane per stage):
  WGSDX lost 30-36% under grid-80 emulation. mma.sync has about half of wgmma's tensor rate: 2+ HMMAs per decoded word
  lose to RS-wgmma for N >= 16 (MS1MAX).

*Why:* a whole evening was spent re-deriving the 64-bit-product decode that RESEARCH.md Part 8 had already rejected
("IMAD.HI / IMAD.WIDE 4 (so the 5-ALU decode with a 64-bit product is slower)").

*How to apply:* grep RESEARCH.md for an idea before building a bench for it. Remaining levers are startup, handoff /
switch latency, tail / imbalance, W-unit per-unit overheads (see phase1-b-loads, cold-code-fifo).

Nov 2 re-check (dev/d1k_test.py --trace -DD1_PROF/-DD1_SWPROF): D1K per unit = mma ~1400 cycles (ALU-pipe-bound: 7.5 ALU
ops per word at half rate, 2 consumer warps per SMSP) + ~250 descriptor/contention + ~150 post; phase-1 B switches only
430-760 cycles (2-3 per CTA). ~4% consumer slack vs the H200's 1880-cycle DRAM period: co-limited, no cheap cut. Also
dead Nov 2: D1K 2 CTAs/SM (+28%), D1_STAG staggered start (neutral), W-path ONESTAGE code merge (flush placement cost
dominates), WGSFCI sweep (3 stays).

## dynamic-queue-claims

*D1K's one-ahead unit claims are not its stream limiter; claiming further ahead (NCLAIM 3, +deeper TMA) loses 3-5% on
the H200 by delaying the end zone*

Nov 2 (lab177, H200, paired 300 reps): D1_NCLAIM=3 alone x0.965 / 0.987 / 0.994 at E=2/3/4, with DEPTH0 3 or DEPTH 3
x0.95-0.996. The loss is a fixed ~0.6-0.9 us: units reserved ahead are processed late and unbalance the end zone; no
steady-state gain appeared at E=4/5. Native H100 agreed (+4..+8%). D1_STATIC (no claims) is +2..+3% natively.

*Why:* the hypothesis was that the claim atomic's round trip, queued behind the SM's in-flight TMA bytes, caps D1K's
stream (~4.3 TB/s on the H200 vs the A path's ~4.7). It does not: the gap has another cause (open).

*How to apply:* keep NCLAIM 1 with the just-in-time end zone; do not re-test claim depth or static schedules for D1K.
Related: startup-lessons, sm-response-queue, per-unit-sync-cost.

## epitanh-accuracy

*EPITANH (tanh.approx SiLU in the W-path phase-A epilogue) is -1.12% on H200 W shapes and numerically benign: measured
silu abs error <= 1e-5 (PTX's 2^-11 bound is loose); adopted Nov 4 as v330*

H200 xlab112 (Nov 4, v321 MAIN, 9 cases bs64-384, null +0.02%): EPITANH -1.12% (every case -0.6..-1.5%). Oct had
rejected it on PTX's documented 2^-11 bound ("lower-accuracy SwiGLU"). Measured on sm_90 (scratch/sync/silu_acc.cu, x in
[-20, 20]): silu abs error <= 1.0e-5 everywhere, rel <= 1.8e-4 for x >= -8; only x < -8 (|silu| < 2.7e-3) goes to 100%
relative while staying < 1e-5 absolute; bf16 roundings differ for 0.6-1% of values in [-8, -2). Output vs EPIRCP
4-5.6e-4 rel L2 (tolerance 1.5e-2). fp32 compute, bf16 activations: same class as __expf / rcp.approx. v330 = v321 +
M:-DOKC_EPITANH=1 (MAIN only; W32 not H200-tested, local grid 80 mixed).

*Why:* the W-path phase-A epilogue is instruction/XU-heavy at wide N; EPITANH drops ex2 + 3 Newton steps for one
MUFU.TANH + 3 FMA-pipe ops.

*How to apply:* measure approx-instruction accuracy on the hardware before rejecting on documented bounds; check
per-element abs error vs the bf16 quantum and the output rel-L2 vs REL_L2_TOL. Told the layer (their XMOE copy can take
the same define). Related: h200-consumer-bound-w, w-path-transition-dead-ends.

## gpu-fence-cost

*GPU-scope release/fence under a TMA weight stream costs ~11 us (H100); CTA-scope ones ~0.1 us; external kernel's
unit-end flushes pay it*

bench/relcost.py (local H100, Oct 31): with a 4 x 36 KB TMA ring streaming on the SM, red.release.gpu /
fence.acq_rel.gpu / fence.sc.gpu take ~10.9 us median for the issuing warp (0.7 us unloaded); bar.arrive, bar.sync,
st.release.cta, fence.acq_rel.cta, mbarrier.arrive (release or relaxed), red.relaxed.gpu, fence.proxy.async: 0.1-0.16
us. The fence waits for the SM's in-flight loads (other warps' TMAs too) to drain.

*Why:* the external WGS kernel (bs > 32 in our hybrid) releases doneAs / split counts with red.release.gpu at every unit
end: 2-5 us stalls per warpgroup per unit, ~17-21 us per CTA at bs 128/256 (tools/patch_useg.py stamps). XREL v2 moved
the fence to a release warp: then each fence takes ~11 us and phase B waits for the counts (+8%).

*How to apply:* never put a GPU-scope fence/release on a streaming path; use relaxed counters as hints plus
sentinel-validated data (our A path's design), or CTA-scope handoffs. Related: sm-response-queue, public-kernel-hybrid.
Nov 1: NOFENCE (tools/patch_nofence.py: drop the fence before a split unit's read-back; acquire + bar.sync already order
it) is SAFE and -0.46% W time on the H200 (xlab59) -> sub_v224. CTAREL (one release per CTA per unit end via a
512-thread named barrier) crashed the H200 lab (illegal address, not reproducible locally): never ship it. The A path /
D1K have no GPU-scope fences (sentinel-validated data).

## h100-vs-h200-proxy

*Local H100 is a poor proxy for the H200 judge; decide with H200 \"lab\" checks*

Local H100 is DRAM-bound (~3.2 TB/s) where the H200 judge (4.8 TB/s, same SM) is closer to compute/latency-bound, so
startup, handoff and pipeline changes often show opposite signs. Decisions are made from H200 "lab" check runs
(prepare() builds compile-time variants and times them graph-to-graph with cold L2; tools/mklab.py +
tools/lab_template.py).

*Why:* Many variants (v22, v27, 5-slot ring, v59-v63) looked good or neutral on H100 and differed on H200.

*How to apply:* Use H100 only for correctness, traces of mechanisms (tools/tl*.py, addtrace.py), and coarse screening;
budget H200 labs for every decision. Related: gpu-lock-and-hangs.

The judge's H200 runs this kernel at ~1.75-1.81 GHz SM clock (lab trace 'GHz' column: clock64 delta over globaltimer),
although nvidia-smi reports 1980 idle. The A loop (decode ~1730 cycles per 36 KB unit) is then about as long as its
memory time (1.10-1.12 us), and the W path is decode/tensor-bound. Ideas that trade ALU for bytes (e.g. 5-bit scale
compression, -4% bytes / +8-11% INT ops) cannot win there; convert H100 cycle counts with 1.77 GHz.

## h200-consumer-bound-w

*on the H200 the W path at bs128/256 is consumer-bound (stages 169-173 us/CTA vs 150.7 us DRAM floor + ~25 us of per-CTA
pauses); the H100 is DRAM-bound there and undersells consumer-side fixes*

H200 useg budget (Nov 2-3, wg0 per CTA, median): bs256 stages 169-173 | wait1 5.8 | epi 5.8-6.4 | flush 7.4-7.9 | gap
5.4-5.7 us; bs128 stages 141-144 | 5.5 | 4.2 | 6.5-7.0 | 5.1-5.3. The DRAM floor is 150.7 us (bs256) / 136.7 (bs128):
the stage work alone exceeds the stream at bs256, so every consumer pause (epilogue, split flush, first-x wait, segment
gap) lands on the critical path there. The local H100 (3.0 TB/s) is DRAM-bound at those sizes, so EPI0 /
epilogue-offload style bounds measured locally (~1.3%) understate the H200.

*Why:* H200 delivers ~1.55x the H100's bytes per SM while its tensor+stream clock is capped at ~1.81 GHz.

*How to apply:* judge W-path consumer-side changes (epilogue offload, flush, pauses) on the H200 (sub_xlab106 = EPI0
bound, Nov 4); grid 80 is closer than native but still underestimates. Related: w-path-h200-timeline, h200-judge-clock,
w-path-final-pass.

## h200-dram-rate

*H200 steady DRAM read 4.62-4.72 TB/s (~1.04 us per 36 KB A unit per SM); uninstrumented A items run at about that rate;
per-item traces inflate items by 0.15-0.4 us*

Measured Oct 28 (lab85 bench/bwss.py as lab variant 'bwss'; lab87 MOE_WSC per-phase cycles/ns):
- Steady-state read BW over the common window of all 132 SMs, cold L2: 36 KB TMAs x 2 in flight 4.665 TB/s, x 4 4.666,
  interleaved chunks 4.72; L2::evict_normal only 4.18 (keep evict_first). => one A unit per SM per ~1.04 us.
- SM clock is the same in both phases (~1.78 GHz) and stage_mma is the same (~770 ns, ~1,380 cycles).
- Instrumented item intervals (MOE_IT2, MOE_WS, MOE_WSC: globaltimer reads per item) show phase-0 A items at 1.2-1.5 us,
  but kernel totals put uninstrumented same-expert items at ~1.03-1.07 us, i.e. at the DRAM rate. MOE_STAG (+0.24%) and
  stag 700 ns (+0.41%) do not help either: A items are NOT consumer-bound.

*Why:* a morning was spent chasing a "13-24% consumer-bound A path" that was an instrumentation artifact.

*How to apply:* never infer bound-ness from absolute item times of traced builds; use kernel totals or cycle ratios
within one build. The A path is at the DRAM rate; remaining levers are fixed overheads (start-up, handoff, switch B
loads, tail) and W units. Related: decode-limits, h100-vs-h200-proxy.

## h200-emulation-grid

*run the persistent kernels on ~80 of the H100's 132 SMs (tools/judge_local.py --grid 80 --no-base) to emulate the
H200's DRAM bytes per SM-cycle; reproduces the H200's W-path ranking*

Oct 31: the H100 cannot rank compute-vs-memory-sensitive variants at 132 SMs (its DRAM is ~35% slower per SM than the
H200's). Launching the submissions' persistent kernels on fewer SMs restores the H200 balance: `python
tools/judge_local.py --no-base --grid 80 [--only bs,...] subA.py subB.py` (the --grid option rewrites every "grid" entry
of the prepared state, hybrids included; SGLang's baseline cannot be restricted, so compare our submissions to each
other only).

Validation (external WGS W path vs our full build, bs128 / bs256 time change): native 132 SMs +4.6 / +4.3% (the known
H100 result), grid 96 -0.3 / -2.1%, grid 84 -3.7 / -6.2%, grid 76 -7.1 / -8.8%; the judge H200 shows about -5.0 / -7.0%
-> ~80-82 SMs (~20 B per SM-cycle at the H100's ~1.82 GHz in-kernel clock).

Oct 31 wave: the emulator's A-path calls held on the real H200 too (CSC a8nc d1 / J8 predicted +4..+6%, measured +6 /
+7%; PACKSC+ACC4+ROTRED predicted ~+13%, measured +7..+12%; W-CSC predicted -2.8..+4.5%, measured +3.4%), and it
reproduces part of d1's H200 fixed cost (grid 80: ~6.9 us vs 4.4 at 132 SMs; H200 ~8.6). It does NOT reproduce per-CTA
load-balance effects (80 CTAs average cost-model errors out), but the shipped WGS tables beat refits there and on the
H200 alike (xlab28: fitted tables +6.3%).

*How to apply:* pre-screen every compute-sensitive change (W path, A-loop compute, CSC, ring depth) with --grid 80
before spending H200 checks; fixed costs (start-up, tail) are relatively smaller in emulation (the run is ~1.65x
longer), so confirm start-up/tail changes on the H200. Related: h100-vs-h200-proxy, local-judge-replica.

Nov 3: the emulator overstated two W-path END-GAME changes: GATHC (coalesced gather) grid 80 -0.4..-0.7% -> H200
~neutral; EFIN 2 (barrier-free final) grid 80 -0.7 / -1.5% (bs128 / 256) -> H200 +0.5..+0.8 / -0.05..-0.25%. Start-up /
tail / gather changes need an H200 lab, not grid 80. The mkxlab harness works on the H200 again once patched with
scratch/xlab_dbgpatch.py (progress prints, per-rep event sync): xlab76 passed after xlab74/75 crashed.

## h200-judge-clock

*An SM that runs tensor ops (HMMA/wgmma) while streaming memory drops to ~1.81 GHz on the H200 (1.98 otherwise); NVML
does not show it; not avoidable*

Labs 109-115 (Oct 29, judge's H200, 'clk' analyzer in tools/lab_template.py, in-kernel clock64/globaltimer):
- 1.98 GHz: pure DRAM stream (plain loads or TMA), ALU-only, the A loop (decode + HMMA) on shared-resident data, TMA
  stream + decode only, TMA stream + LDS only, HMMA SMs next to separate DRAM-streaming SMs.
- ~1.81 GHz: TMA + HMMA only, TMA + full A loop, cp.async + A loop, direct LDG + A loop; our kernel 1.75-1.80 (A-only
  and full builds alike). NVML reports 1980 MHz and no throttle reason throughout.
- So: tensor-core activity and memory streaming on the SAME SM => ~-9% clock (per SM, not chip-wide). clock64 keeps
  counting while warps sleep (bench/clksleep.py), so the reading is a real clock.

*Why:* a day went into "is it NVML, sync gaps, power, TMA?". The A path is consumer-bound at this clock (IT2 data wait
0.04 us per unit), and no compute tweak (NCW16, APROBE) moved it.

*How to apply:* budget cycles at ~1.78-1.81 GHz for our kernel. Do not re-chase the clock: FFMA dot products cost ~2x
instructions, and load-only / compute-only SM splits leave too little compute. Competitors pay the same cap. Related:
sm-issue-bound, decode-limits, h100-vs-h200-proxy.

lab128 (Oct 29): also capped (1.813 GHz) when a PEER SM's TMA fills this SM's shared memory (2-CTA cluster, remote TMA):
cluster role swaps cannot avoid it.

## h200-lab-crash-tail

*H200 lab crashes (illegal address) lose their evidence — the judge keeps only 16 KB of output and CUDAEvent warnings
fill it; xlab108/109 crashed Nov 3, variant unknown*

Nov 3 22:35: sub_xlab108 (XL2=1 / XL2=2 / MS1X4) and sub_xlab109 (AXDEF / DMASK) crashed on the H200 with "illegal
memory access" in prepare, while xlab110 on the same v296 base passed and both pass locally (also with the baseline
prepared first, the judge's first=baseline order). The 16 KB output tail was nothing but "CUDAEvent ... illegal memory
access" warnings, so the faulting variant is unknown. The layer ran AXDEF in-layer on the H200 without a fault.

ROOT CAUSE (memcheck, Nov 3 23:49): use-after-free in the xlab harness. Each variant's `out` was allocated outside the
captured fn; rebinding it freed the buffer its graph still writes in the replays. Fixed by keeping `out` in graphs[tag]
(mkxlab, mktablab, mklab_m8); production allocates out inside the capture, so it is safe. Memcheck under
expandable_segments also falsely flags 36 KB TMA reads crossing page mappings (ignore).

*Why:* a crash inside one variant poisons the context, and every later event destructor prints a warning that pushes the
lab's lines out of the tail.

*How to apply:* any harness that replays graphs must keep every buffer the graph writes alive; run a new lab harness
under compute-sanitizer memcheck once locally (no expandable_segments). Rerun the crashed labs (MS1X4/XL2, AXDEF/DMASK,
EPI0). Also: locally, own-path lab variant builds with DEPTHF=3 deadlocked (tools/mkalab.py), so lab only flags whose
builds have run under stress. Memcheck recipe for a big file (used on the layer's final47, Nov 4): precompute inputs
that need the reference outside the sanitizer (its fp32 attention OOMs under memcheck), call only kernel_fn under it,
and use --kernel-name(-exclude) to split coverage (scratch/layer/memcheck_final47.py). Related: lab-base-buffers,
h100-vs-h200-proxy.

## hot-line-placement

*lab variants looked ~1.8% slower than prod because of WHERE D1K's polled ssp buffer landed; replicating hot polled
lines (D1_SSPR) gives a deterministic ~2% D1K gain*

Nov 3 (local H100, paired D1K labs): null variants (production code, separate module) timed 0.982-0.983 vs prod.
tools/mkd1ord*.py showed it is DATA placement, not code: the first ~2 D1K states allocated in a process run fast, later
ones ~1.8% slower, and the culprit is ssp (per-m-tile sums of squares, [2][8][256] floats) that ~128 combining CTAs
sentinel-poll every round (the few lines' L2 slices decide the congestion). D1_SSPR=R (tools/patch_d1sspr.py: R
replicas, CTA b polls replica b % R) made every placement fast: SSPR=4 x1.018-1.019, SSPR=8 x1.024 vs unreplicated.

*Why:* many SMs polling the same few L2 lines congest the owning slices; placement luck decides how badly.

*How to apply:* (1) every paired lab needs a null control (a separately built copy of the production code) and variants
are judged against it -- past marginal "losses" of 0.5-2% (lab172 NCW16, lab176 COMB1, lab180 D1_CSC, xlab43 EARLYW,
today's XFIRST / FINREL / D1_SUB4) may be this bias; (2) look for other hot polled / atomic lines (W path grid barrier
counter, doneAs, D1K inter rows) and replicate them. Related: d1k-paired-only, tma-copy-granularity,
stack-frame-confounder.

## judge-like-routings

*The lab's old diag routings misrepresent the judge (v32 hot expert 86-97 tokens, not 36); use the J8/J16/J32/J128/J256
lab shapes*

Judge routings come from reference.generate_input (normal dist, busiest-GPU rotation), varying per repetition. Medians
(300-600 seeds): d1 2 experts; v1 8; d16 12 (no expert > 8 tokens at the median); d32 16 experts / 17 8-column passes;
v16 23 experts (max ~48); v32 25 experts with a HOT expert of ~86-97 tokens (2 W passes) and ~6 experts of 9-16 tokens.
The lab's old v32 diag (max 36) never exercised multi-pass W experts, so W-path flags (WPASSL2 etc.) were judged blind.

*Why:* lab A/B decisions on unrepresentative routings mislead; e.g. the full build beats MPASS on J32 locally (H100) but
not on the judge.

*How to apply:* tools/lab_template.py now times _LAB_TIME_SHAPES incl. J8/J16/J32/J128/J256 (seeds 20053/20127/
20276/20221/20059, sampler copied from generate_input, verified identical); traces take them via ONLY:J128+J256.
Related: h100-vs-h200-proxy, code-footprint.

Oct 30 confirmation: TASK.md says every repetition gets fresh inputs (new routing), so seeds 401-406 do NOT fix the
scored routings. Scored v141 times match the J shapes, not the seed shapes: d16 90.6 vs J16 90.0 (seed d16 80.7), d32
122.9 vs J32 123.3 (seed d32n 145), v16 185.8 vs J128 187.5 (seed v16 161.6), v32 232 vs J256 228 (seed 214). A memory
claiming "scored shapes fixed = seeds 401-406" was wrong and was deleted: judge variants by the J columns.

## judge-node-effect

*Judge runs land on different H200 nodes (okc status result.machine.node); node ...bvj3jaur is ~1.5-2% faster for our
MoE (mean 2.504 over 7 jobs vs 2.44-2.47); all our >2.49 scores came from it*

okc status <job> --json -> result.machine.node (e.g. n-eltcnswy54zytx2pxubvj3jaur), plus gpu_before/after clocks and
temperature. Tabulated Nov 5 00:55 UTC over ~200 MoE runs/checks (profiles/runs_by_node.json): node ...bvj3jaur averaged
2.504 (7 jobs, max 2.5193) while the other ~35 nodes averaged 2.44-2.47 on the same code generation; v296s 2.5123, v337s
2.5163 and every score above 2.49 came from it. The effect is uniform across the A / W shapes (d16, v1, v16, v32 all
+2-3%), i.e. a faster memory system for our DRAM-bound kernels relative to SGLang.

*Why:* cross-run comparisons are node-confounded; a 'high draw' is mostly landing on that node (~3.5% of jobs). *How to
apply:* compare variants only within one job (paired labs) or on the same node; read result.machine.node before trusting
a scored-run delta. Related: judge-score-mean-ratio, d8k-and-duplicates.

## judge-score-mean-ratio

*the judge's per-shape speedup is ~the mean over 100 replays of (B_i - ov)/(R_i - ov): small-E bs-1 replays dominate d1,
fixed costs are worth more than proportional ones*

Reverse-engineered Nov 3 from profiles/sub_v270.*.json: each benchmark has runs_ns (ours, raw event times, fresh routing
per replay), baseline_runs_ns (SGLang, same replays) and replay_overhead.overhead_ns (= 2 x one_ns - two_ns, ~3.9-4.4
us). ratios[i] = (baseline_i - ov) / (ours_i - ov) exactly; the reported speedup (paired_ratio) is ~the MEAN of these
ratios (d1: mean 3.363, reported 3.365, median 3.11); median_ns = baseline_ns / speedup (derived). The score is the
geomean of the six per-shape speedups.

*Why:* a mean of ratios weights replays where our time is small: at d1 the E=2 routings (51%) with ratio ~3.3-3.7 pull
the mean far above the median, so cutting fixed per-call cost (start, tail) raises d1 more than a proportional cut of
the streaming part.

*How to apply:* rank d1 changes by their effect on the smallest-E replays; fixed-cost levers (tail, start) beat body
levers at bs 1. tools/runcmp.py compares scored runs per shape. Related: per-us-leverage, judge-like-routings.

## lab-base-buffers

*H200 lab variants share the base's prepare() state; layout/size changes need that version as the lab base*

Lab checks (tools/mklab.py) run every variant's kernel against the state built by the BASE submission's prepare(). A
variant that needs a bigger or differently laid out buffer (e.g. v86's 1024-int ctrl vs v81's 128) reads out of bounds
and can hang the whole run: lab33 hit the 15-minute timeout and cost a check.

*Why:* a lost check and an hour of H200 time on Oct 26. *How to apply:* when a version changes any state buffer, make it
the lab base and put older versions in as SRC variants. Always let the local tools/runprep.py dry run finish and grep
for the `sum` lines before submitting. Related: gpu-lock-and-hangs.

## lab-replicate-first

*A single H200 lab can show a large, routing-consistent per-variant gain that is a per-process artifact (NMTSH -3.7% in
alab4, 0% in alab5 / scored run / layer A/B); replicate before shipping*

Nov 4: alab4 showed NMTSH (A-path producer's runtime division -> shift) at J16 -3.68%, L16 -3.78%, J8 -1.56%, faster on
every one of 14 routings, with a clean nul control. The replicate alab5 (same binary, same routings) showed -0.2..+2%
(neutral), the v335 scored run showed no d16 change, and the layer's in-layer A/B showed neutral. Combined variants in
alab4 (NMTSH + ATANH) already hinted at it (-0.4..-1.4% only).

*Why:* variant modules compiled/loaded in one lab process can land in lucky/unlucky code or memory placements; the nul
only controls for the base build's placement, not each variant's.

*How to apply:* before a scored run or a peer port, replicate any lab win > ~1% in a second lab (ideally with a
layout-shifted copy of the variant) or confirm it in a scored run; distrust wins that combinations do not reproduce.
Related: hot-line-placement, code-footprint, h200-emulation-grid.

## layer-knob-sweep-traps

*Nov 5 in-layer knob sweeps: multi-graph round-robin sweeps produce fake multi-us wins for variants with private scratch
copies (mgrid); confirm any big win with a 3-graph A/B + CUPTI spans*

Nov 5 05:50 UTC, decode-layer knob-value sweep (sub_final62d.py, local H100): in a 17-graph round-robin event-timed
sweep, A-path grid variants (mgrid 128/130/124, each with a private copy of the A path's scratch) showed +4..+10 us at
v1/d16. A clean 3-graph event A/B and CUPTI kernel spans of the same graphs showed 0 (grid130 at d16 was even 7.8 us
worse in CUPTI). Even same-grid private-scratch graphs time ~1.3 us faster in single-replay events (placement). Sharing
A-path scratch (mctrl/mxp/mip/...) between graphs with different grids deadlocks graph replays, and a sweep that
included _MPETRIGS=1 also hung.

*Why:* many graphs plus private buffers change memory placement and replay interplay; event timing then shows gains no
kernel has. *How to apply:* treat any multi-us sweep win as suspect until a small A/B (base, null, candidate only) and a
CUPTI span comparison agree; always include a separately captured null graph; run hang-prone variants under a watchdog
(scratch/layer_knobsweep.py has one). Related: hot-line-placement, lab-replicate-first, layer-moe-port.

## layer-moe-port

*Nov 5 port of our A-path PACKSC + MPL2 into the decode layer's T 2-16 MoE fork (_MOEX bit 128, -DMOENEW); verified
bitwise MoE-only; the layer's whole output is nondeterministic so whole-layer bitwise checks are invalid*

The decode layer (muse_decode_layer) embeds forks of our MoE: moe8 at T=1 (theirs), an old copy of our A path at T 2-16
(module muse_layer_v287_moe, predates PACKSC/MPL2 but has DQ1A as runtime _MOEDQ1/_MOEDQ1PC knobs, NOCNT/EARLYARR as
_MOEX bits 1/2 tested neutral in-layer), and alygg77's WGS fork at T>=17 (has EPIPK/EPITANH/runtime cost tables; lacks
our W32 build and FWARM).

Nov 5 03:50 UTC: tools/patch_layer_moenew.py writes scratch/layer_moenew.py = their sub_final62a.py + PACKSC (stage_mma)
+ MPL2 (A-unit TMA evict_normal for nche > 1, MPASS) under #ifdef MOENEW, enabled by _MOEX bit 128 (MUSE_MOEX=144).
Proof: scratch/layer_moenew_moeonly.py runs both builds back to back on the same MoE inputs per call: 16/16 bitwise
equal. Their harness 13/13. Their H200 A/B was ab368.

*Why:* whole-layer outputs differ between two production runs (7/8 cases in a control), so verify MoE ports by wrapping
_moe_mod and comparing the moe_forward output (arg 11) on identical inputs, not the layer output. *How to apply:* for
future layer ports, gate on a free _MOEX bit and keep the default byte-identical.

Nov 5 05:30 UTC: MPPF / MPPF2 (prefetching the A path's first W13 units into L2 before its PDL wait, planned from
moeprep's routing) are dead: v1 (moeprep last-arriver flag) -1..-3.5 us locally, v2 (generation-tagged ids, no fences)
neutral locally, H200 +0.9..+2.6 us worse. build_order's early TMA already hides the first unit's latency behind the A
path's setup, and anything added to moeprep's tail delays the PDL wait release. Plan replication was exact (STAT
counters: 100% match), so the idea itself, not the implementation, is what failed.

## local-judge-replica

*tools/judge_local.py replicates the judge's timing on the local H100 (fresh routing every repetition, SGLang baseline,
paired ratios); v150c scores 1.996 locally vs 2.362 on the H200*

`docker exec okc bash -c "cd /work/muse_moe_w4a16 && python tools/judge_local.py --reps 60 [--only 128,256] sub_a.py
[sub_b.py ...]"` (takes /work/.gpu.lock; ~6-10 min for all six shapes with the baseline). Fresh inputs every repetition
copied into the captured graphs' tensors, SGLang (baseline.py) and each submission alternate on the same inputs with a
cold L2, fixed graph cost subtracted, median of paired ratios per shape, geomean; several submissions in one run also
print paired A/B %.

Oct 30 baseline: v150c local H100 geomean 1.996 (bs1 3.08, bs16 1.73, bs32 1.31, bs8 1.90, bs128 2.06, bs256 2.33) vs
H200 judge 2.362. The H100 is more memory-bound (3.35 TB/s): W-path compute changes show less locally, so confirm W-path
ideas on the H200 (lab J128/J256 columns). Related: judge-like-routings, h100-vs-h200-proxy.

## mbarrier-publish-race

*Per-lane smem data published via one lane's relaxed mbarrier arrive is racy; test determinism with repeated identical
inputs*

In the MoE kernel, consumer warps wrote partial sums to shared memory from all lanes and lane 0 alone did a *relaxed*
mbarrier arrive (no __syncwarp). The reducer occasionally read other lanes' stale partials. It hid for many versions
(0/150 runs) until a timing change exposed it (~10% of runs, small wrong rows).

*Why:* Relaxed arrive by one lane does not order other lanes' shared stores; correctness checks with tolerance (1.5%)
did not catch it.

*How to apply:* For any "lanes write smem, one lane arrives" handoff use `__syncwarp()` + `mbarrier.arrive.release`; for
async-proxy (TMA) overwrites of buffers read by the generic proxy, add `fence.proxy.async.shared::cta` after observing
the release. After any change to pipeline timing, run a determinism test (same input, 100+ runs, compare bitwise:
tools/determ.py) besides tolerance checks. See h100-vs-h200-proxy.

## nov3-h200-runs

*Nov 3 evening H200 scored runs - v296 (SSPR + EPIPK/EPIRCP, W32) 2.5123; EPIPK real (+0.3..+0.9% W shapes), b0 for
bs17-32 -3.5% d32, D1K grid-80 wins (NCW16/BPIPE/pairing) show no H200 d1 gain*

9 scored runs Nov 3 16:00-16:25 UTC (per-shape speedups, runs grouped by identical code):
- W path: EPIPK + EPIRCP (tools/patch_epipk.py) d32 1.704 -> 1.719, v16 2.651 -> 2.658, v32 2.971 -> 2.987 (3 runs
  each): H200-real although the H100 called it neutral. bs17-32 on the A full build (b0) 1.645 vs W32 1.704 (-3.5%).
- D1K: per-replay terciles show every variant (old / SSPR / NCW16+PMAX16 / +BPIPE / +ENDX3) at ~20 us for E=2 and ~26.5
  us for E=3 within ~1%: the grid-80 gains (+1..+3.9%) do not transfer. D1K on the H200 ~ 7 us fixed + 6.5 us per
  expert; lab168 nowaitc: the global-ssp wait chain costs 1.7-2.1 us per call.
- d1 run-to-run spread (+-2%) is mostly each run's random E mix; d16 / v1 (same code, 8 runs) +-1%.
- v296s scored 2.5123 (a high draw: true mean ~2.465).

*Why:* the H200 W path is consumer-bound at bs128/256 (small consumer-side savings count); D1K's H200 limiter is not
what grid 80 models.

*How to apply:* rank W-path consumer changes and every D1K change only on the H200 (paired labs); Nov 4 labs: d1ab11 /
d1ab22 / d1diag1 / d1diag3, xlab96 / 98 / 105-110; base for combinations = sub_v296. Related: h200-consumer-bound-w,
d1k-pairseq, judge-score-mean-ratio.

## nov3-local-exhausted

*Nov 3 local sweep: decode, epilogue, phase order, knobs, B switches all at their optimum; published MoE decode kernels
(MonoMoE, warp decode, Triton MXFP4) are behind ours; remaining gains need H200 diagnostics*

Nov 3 06:40-08:45 UTC (local H100 + web): EPI0 bound ~1.3%, CTAOF / BPERM / EPIPK / EPIRCP / FWARM / WGSFCI re-sweeps
neutral or worse; ncu W loop 17-18 instr/word at 61% issue; A-path B switches (h reload behind the weight FIFO) cost
~2.5 us/CTA locally, 4-5 on the H200, and every hiding scheme already lost there. Web: Triton's Hopper MXFP4 decode uses
the same subnormal trick but more ops than DQ7; MonoMoE (H200 FP8 megakernel) 21-58% of HBM peak at B=1-8; Cursor warp
decode 58% (B200). Our D1K body streams ~92% of peak.

Later Nov 3 (08:30-09:10): ptxas code-gen options (--register-usage-level 2/8/10, -O2) dead on W / A / D1K; weight
placement spread D1K 0.8% (stable but tiny), W path noise (rankings flip): no placement autotuning; judge_local
comparisons of different submissions carry +-1-2% placement noise (each prepares its own weights); nearby shapes have no
cliffs. New tools: tools/mkd1diag.py (H200 D1K end-game stamps), tools/mkd1ab.py (paired D1K A/B lab).

*Why:* the remaining gap is not a published technique we lack; it must be engineering of fixed costs we cannot see on
the H100 (H200 hand-offs measure ~2x the H100's).

*How to apply:* spend H200 checks on diagnostics (sub_d1diag1, sub_xlab98, sub_plab2) before building; do not re-run
local micro-sweeps of the decode / epilogue / phase order. Related: w-path-transition-dead-ends, w-path-h200-timeline,
decode-limits, phase1-b-loads.

## nov4-afternoon-dead-ends

*Nov 4 15:00-16:00 checks: CTAOF dead on H200, D1K half-unit end zone (HALFT) 5% worse, FP4 codes exactly 4.0 bits
entropy, XNOREL bound small; the codebase is at a deep local optimum*

Checked Nov 4 afternoon (v335 base), all dead:
- CTAOF (float-guess wgs_cta_of instead of the 64-bit divide CALL): H200 xlab118 +0.12% (nul +0.05, fw63 -0.00).
- D1_HALFT (timing bound: last expert's W2 as 512 half-size queue units): local native x0.999, grid 80 x0.942 (5%
  WORSE). Finer end-zone units double the just-in-time claims, each an exposed atomic round trip. No H200 check spent.
- Weight entropy (reference generator): FP4 code nibbles are uniform (4.000 bits), scales 3.71 bits / 31 distinct
  values. Only scales are compressible (~5% of bytes), and CSC already lost on the H200 (consumer-bound).
- W-path sentinel fixups (to drop the split flush's GPU-scope release): the old XNOREL bound was only -0.9% at bs32 and
  0 at bs256 (xlab8 / xlab71), so a correct version would be worth < 0.15% geomean. Not built.
- D1K E=2 H200 budget (d1diag1): tma0 0.74, data0 2.53, body at DRAM rate, done med 14.82 / max 15.74, comb end 18.08;
  the end (spread 0.9 + last unit ~1.0 + tail 2.3 us) is latency chains already trimmed (CPOLL, SSPR, CRED).

*Why:* a second pass over "big lever" ideas found every one already measured or bounded small; later work should
not re-derive them.

*How to apply:* before proposing a D1K end-game, W-path release or compression idea, check this list and
nov4-final-state, d1k-consumer-bound-h200, phase1-b-loads, w-path-final-pass.

## nov4-evening-wins

*Nov 4 evening: INAEL (A-path inter stores evict_last, ~-0.5% A shapes) and D1_PFW (D1K L2 pre-fill of partial-write
lines, ~+0.5% d1) won on the H200; v338 = v337 + D1_PFW (2.4826 draw)*

H200-confirmed Nov 4 evening (paired labs, two copies each):
- INAEL (tools/patch_inael.py, -DINAEL in EXTRA_FLAGS): A-path reducer inter-row stores with L2::evict_last. alab9 J8
  -0.86 / J16 -1.02 / L8 -1.03%, replicate alab11 -0.17 / -0.10 / -0.33% -> ~-0.5% on bs 8-16. Neutral in the decode
  layer's copy (fewer routes there).
- D1_PFW (tools/patch_d1pfw.py, -DD1_PFW in _D1K_FLAGS): after routing, prefetch.global.L2::evict_last of this call's
  inter rows + ssp segments (written 16 B / 4 B at a time; after the judge's flush they live in DRAM). d1ab34 ~+0.5%.
- Scored: v337s (v335 + INAEL) 2.5163 (a high draw); v338s (v337 + D1_PFW) 2.4826. Same-code shapes moved 1.6-3% between
  these runs: run-to-run spread is large; true v337/v338 ~2.49-2.50.

Dead the same evening (H200): touches off / LTOUCH-only off, RTOUCH (plain-load touches), APFW (A-path pre-fill),
D1_INEL, PIPECLAIM (copies disagree), W2L2 (local +9..+13%), D1K ENDX/ENDD, CTAOF. Dead later (21:00-21:45 UTC, H200
queue ~4 min per check): RTOUCH2 (non-blocking loader touches), D1_PFW2 / APFW2 (zbuf-row pre-fill for the combine's
polls), FXPF2 (fixup-slot / doneAs pre-fill from the consumers after the join: phase-A slots +0.38%, count lines only
+0.09%), DQV3 decode (6 ALU ops: decode-only -5.4% but decode+mma.sync unchanged in bench/dq.py: the A loop is not
ALU-bound). D1K placement: d1ab36's identical-module nul ran 2.5% faster than prod (fresh state buffers only), but
d1ab37 (prod + 3 fresh states) spread <= 0.7%: bad placements are occasional, a prepare-time pick
(tools/patch_d1pick.py) is not worth it. mkd1ab's 'nul' is the SAME module as prod (_d1k_module caches by flags): it
measures buffer placement.

*Why:* the final candidates are listed above, and the A-path L1 touches are essential. *How to apply:*
final code = sub_v338.py (validated). Related: sm-response-queue, nov4-afternoon-dead-ends, nov4-final-state.

## nov4-final-state

*Nov 4 afternoon MoE state: best code v335 (v321 + EPITANH MAIN + neutral NMTSH), scored 2.4792; runs 17 / checks 28
left*

Scored Nov 4: v321s 2.4730, v330s 2.4622 (EPITANH), v335s 2.4792 (v330 + NMTSH) - all within single-run noise (+-1-1.5%
per shape). True-mean ranking: v330 ~ v335 ~ v321 + 0.4% (EPITANH, paired xlab112 -1.12% on W shapes, confirmed in-layer
by the decode-layer work's ab318).

Dead today on the H200: FIRSTSPLIT 1/2, ENDX/ENDD, DEPTHF_W (deadlock), WGSFCI, GATHV, FWARM 32/96, GATHB 16, WGSREORD 0
(+6%), WGSA/WGSB table tweaks, NMTSH (lab artifact), ATANH (small).

*How to apply:* final code = sub_v335.py (validated full suite); do not resubmit identical code to fish for draws.

## nov5-final-state

*Nov 5 (deadline day) state: best code v341 (= v338 + D8K bs2-4 + D1_PEK=4); v341-family runs 2.46-2.49; dead list of
the night*

Best code at the Nov 5 07:59 UTC deadline: sub_v341.py = v338 + D8K for bs 2-4 (v340) + D1_PEK=4 (D1K only,
tools/patch_d1pek.py; H200 d1ab40 +0.7..+1.6% d1 vs same-placement controls).; all 20 Nov 5 scored runs used (v340/v341
family 2.4631-2.4946, best v341p8r 2.4946 with d1 3.527); none landed on bvj3jaur.

Dead (do not retry): D1_SUB4+SUBFIRST, D8K at bs8 in any config (incl. D8_PEK=4), D1_LQ late-quarter B (-2.7% native:
post-B work runs at solo speed anyway), D1_HOIST, IMAD.WIDE decode rotations (-27%), A-path APEK / NPART 8 / ptxas
reg-usage-level (A-path schedule already good), W-path FWARM 48/56 (+-0.4%), SSPR 8. Structural limits found: D1K body
is DRAM-bound on the H200 (6.1 us/expert slope); E=2 tail after DRAM done ~5 us (B handoff, W2 of the last expert,
reducer, combine); bs256 hot experts need 1.27 extra 64-token passes on average and their bf16 tensor work alone exceeds
the DRAM time (FP8 activations are forbidden by TASK.md).

*Why:* start from v341 and do not re-test the dead list. **How to apply:** see ptxas-schedule-roll for the
D1K schedule lesson; judge-node-effect for run noise.

## pbp-dynamic-tail

*Dynamic phase-B tail (PBP) for the W path wins on the native H100 but loses under grid-80 emulation; why and which
variant*

Nov 1: tools/patch_pbp.py adds OKC_PBP to the external WGS kernel: static stream-K covers phase B up to a unit boundary
at (1 - PBPF/256); the rest are chunks (OKC_PBPQ per unit) claimed by the weight producer (atomicAdd ctr[1]) and posted
to a 16-entry smem queue that the x producer and consumers follow; pooled chunks red.add scaled partials into ybuf. ybuf
must be zero at launch start: best variant OKC_PBPZF=1 (the final clears every row it read); start-up zeroing variants
(v2/v2b/v2c) lose ~1% natively because any extra traffic near the start-up chain hurts. Native H100: -1.4..-2.2% (zf30 /
zf30q2 best); grid 80: +0.6..+1.3% (the pool lifts the phase-B median but not the max). H200 verdict (xlab54, Nov 1
16:00): every PBP variant +2.0..+2.7%, PBAW +2.1..+2.8%: DEAD (grid-80 emulation was right).

*Why:* with a dynamic pool, delays mid-pool are absorbed (that CTA claims fewer chunks) but delays at the very end are
not (deferring the finisher flush to the end, OKC_PBPDF=1, lost); the H100 gain comes from its own phase-B stage-time
mismatch with the H200-tuned cost tables, so it may not transfer.

*How to apply:* do not combine PBP with EPISS (pooled partials break epilogue-side sums of squares). If the H200 lab
loses, the W-path end spread is phase-A-driven: look at phase-A balance, not more phase-B pooling. Related:
h200-emulation-grid, w-path-end-start-patches, wgs-cost-tables.

## per-unit-sync-cost

*one extra synchronizing probe per A unit (mbarrier test_wait + vote + descriptor LDS) cost ~0.19 us per unit; lookahead
prefetch in the A consumer loop is dead (BPF)*

Oct 31 (BPF, tools/patch_bpf.py): adding a warp-uniform probe of the NEXT slot's descriptor barrier
(`__all_sync(mbar_try(...))` = mbarrier.test_wait acquire + vote + a Desc LDS) before stage_mma made even same-expert
phase-0 items 0.19 us slower each (d1 1.32 -> 1.51 us/item, H100) and every A shape 1-9% slower, with STACK 0 and no
spills. A cp.async prefetch of the next W2 run's rows one unit ahead also does not hide the ~1-2 us response-queue
latency (the lead is only ~1.4 us).

*Why:* the A consumer loop is latency/issue bound at ~IPC 0.66; synchronizing instructions in it stall the warp far more
than their instruction count suggests.

*How to apply:* keep per-unit additions in the consumer loop at zero; anything that must look ahead belongs in a support
warp (loader / producer / helper) or must be issued >= 2 us before use. Related: phase1-b-loads, sm-response-queue,
per-us-leverage.

## per-us-leverage

*geomean value of 1 us saved per shape (bs1 0.66%, bs8 0.26, bs16 0.18, bs32 0.13, bs128 0.093, bs256 0.080); prioritize
small shapes per us*

The score is a geomean of per-shape speedups, so d(ln score)/dt = 1 / (6 t) per shape. At the Oct 31 H200 times (bs1
25.3, bs8 64.3, bs16 93.1, bs32 124, bs128 180, bs256 209 us) one microsecond is worth: bs1 0.66%, bs8 0.26%, bs16
0.18%, bs32 0.13%, bs128 0.093%, bs256 0.080% of the geomean. 3 us on bs1 = 25 us on bs256.

*Why:* big absolute gaps on bs128/256 look attractive but pay ~8x less per us than bs1's fixed costs (start-up ~3.8 us
to first data, phase-1 handoff ~1-2 us, end spread ~2 us, combine ~1.3 us).

*How to apply:* rank candidate changes by (us saved x leverage), not by raw us. Related: decode-limits, startup-lessons,
per-unit-sync-cost.

## phase1-b-loads

*Expert-switch B loads: phase-1 (W2 rows) switches cost ~0.9 us of item time, phase-0 ~0.35; no global reload hits L1
inside the kernel; IT2 \"B\" timing pitfall*

Measured Oct 27 with the IT2 per-item trace extended by flags (phase, key change) and the lab line "B by class"
(tools/lab_template.py; H200 labs 67-70, local tools/runlab_local.py):
- Phase-1 switch items cost ~0.9 us more than same-expert items (H200: ~2.0 vs 1.10 us); phase-0 switches ~0.35 us; the
  first phase-1 item ~1.1-1.6 us of B. d16n had ~3.8 phase-1 switches per CTA, most from the dynamic pool.
- Fewer switches works: a 1-unit phase-1 pool in A-only phases (DQ1_PER_CTA=1 + DQ1A, sub_v128) -0.68% geo.
- Everything that tried to make the W2 rows arrive earlier failed: L1 touches (LTOUCH/HTOUCH/HTLATE), smem staging by
  loader, producer or helper (BSTAGE, PBST, PBST_W2, STG2, also with pipelined claims PC1), speculative loads with a
  late sentinel check (W2SPEC: B time down, item time unchanged), no-allocate stores (INA/ZNA).
- No global RELOAD hits L1 inside this kernel (x or inter rows, ~0.95-1 us through load_b's W2 path), although every
  standalone benchmark (bench/l1fifo.py, bench/l2rw.py: TMA stream, 194-226 KB smem, rows written in-kernel by other SMs
  or by the same SM, 2-byte stores, 64 MB buffer) reloads from L1 in 0.16-0.29 us. Not the helper's polls, clearing
  stores, carveout, TLB or compile flags. Mechanism unknown.

*Why:* a day of experiments rested on IT2 "B" numbers that are not comparable across paths: load_b for x rows returns
without waiting (its latency lands in stage_mma's first MMAs), while the W2 path waits inside load_b for its sentinel
check. Compare ITEM times, not B, and force the data to be consumed when timing a load.

*How to apply:* treat any non-L1 global load in the kernel as ~1 us behind the SM's in-flight weights; reduce the number
of such loads (fewer runs/switches) rather than trying to prefetch them. Related: sm-response-queue, sm90-l1-prefetch,
cold-code-fifo.

## ptxas-schedule-roll

*Tiny semantically-neutral code changes re-roll ptxas's schedule of the whole D1K HMMA/decode loop (+-2.5% grid 80,
~+-1% H200); D1_PEK=4 was a good roll (v341); judge labs need same-placement controls*

Nov 5 (last day): D1_PEK=4 (tools/patch_d1pek.py, D1K partial-buffer-empty wait once per 4 items) measured +2.5% under
grid 80 and +0.7..+1.6% on the H200 (d1ab40, vs pek1/nul controls), bitwise-identical outputs. The cause is NOT the
removed waits: PEK 2/3/5/6/7/8 and NPART 16 are ~prod or worse; the SASS shows ptxas re-scheduled the whole consumer
HMMA/decode loop for PEK=4 only (798 changed lines vs 10-18). The A path's loop showed no such luck (APEK, NPART 8,
reg-usage-level: all -0.5..-1.7% at bs8/16). PEK=4's schedule is stable under other D1K knobs (PMAX, NSTATHI, NSTAT,
AUXNS within +-0.3%).

In mkd1ab labs the "prod" variant keeps a ~1.5% placement edge even over identical-code "nul" (d1ab39, d1ab40): judge a
variant against nul / an equivalent-code control (e.g. PEK=1), not against prod.

*Why:* the D1K consumer loop is latency/issue-bound, so instruction order matters by percents; noise of the same size
comes from placement.

*How to apply:* any D1K edit re-rolls the schedule -- re-measure under grid 80 with a same-code null, then H200 with two
copies. Keep v341's _D1K_FLAGS + patch when porting D1K (the decode-layer work was told). Related:
d1k-consumer-bound-h200, hot-line-placement, lab-replicate-first.

## public-kernel-hybrid

*Public Apache-2.0 alygg77/vjeux MoE kernel beats ours on the H200 for bs>=128 (+5% v16, +7.5% v32) but loses bs<=32 and
loses everything on the local H100; hybrid sub_v151 dispatches by batch size*

Oct 30 same-day H200 checks: ours v150c (d1 3.163, d16 2.092, d32 1.667, v1 2.331, v16 2.459, v32 2.729) vs alygg77's
public file (var/ext/ext_alygg77.py, from github.com/alygg77/okc-muse-spark-kernels, itself vjeux/okc-2026 + KPERM3)
(3.069, 2.030, 1.641, 2.199, 2.589, 2.933). On the local H100 theirs is slower on EVERY shape (+4-8%). tools/mkhybrid.py
builds ours-for-bs<=32 + theirs-for-bs>32 into one file (their names prefixed _X_, notices kept, only their MAIN build
compiled, cold prepare 76 s); sub_v151.py scored a7145218ae674272 (expected ~2.41).

Their own docs (var/ext/alygg77/docs/*.md) say their W stream is boundary-bound (unit ends 1-7 us each, 10-22 us per
CTA), fences cost by count (~0.13-0.9 us each), and list closed ideas (4th weight slot, dynamic tail claims, moving
fences to helper warps, WGS32, removing the d16 second read).

Oct 31 patches (tools/patch_*.py, chained into var/ext/ext_alygg77_xall.py, all off by default): XREL release warp
(inlined: neutral on the H100, correct), XREL2 (+split counts, needs DFIN 3: +1.35% H100), USEG per-segment stamps,
XNOREL (racy upper bound), FINC (dead), XSENT (sentinel-validated xB, +2.3% H100). Their "moving fences to helper warps"
closure was probably the same stack-frame trap (a __noinline__ helper gives the kernel a STACK frame).

*Why:* reuse of public Apache-2.0 OKC code with attribution is established practice in this challenge (alygg77 itself
submitted vjeux's file unchanged with a header). **How to apply:** judge W-path ideas only on the H200; improve v16/v32
inside the _X_ section, bs<=32 in our own kernel. Related: local-judge-replica, h100-vs-h200-proxy.

## reducer-smsp-imbalance

*Consumer warps 1/5 (SM sub-partition 1, shared with the reducer warp) are 5-6% slower in the A loop on every H200
shape; the CTA paces at them*

Older H200 'wsce' MOE_WS traces (per consumer warp, per A item): stage_mma 834-853 ns for warps 1 and 5 vs ~787-810 for
the others on d32n, v1, v16, v32; warps 1/5 show the least data wait (everyone else waits for them). A units are
consumer-bound on the H200 (~1.04-1.12 us vs 1.04 DRAM), so the pacing warp matters.

*Why:* the reducer warp's per-unit work (8 LDS.128 + adds + epilogue, ~0.5 us of activity) shares issue slots with the
two consumer warps on its sub-partition.

*How to apply:* fixes built Oct 29 in sub_v150.py: RED2 (A-only builds, 16 warps: reducers on sub-partitions 1 and 3,
alternate posts), RED_SUSP / MOE_SUSP (suspend-hint waits), NCW16+RED2 (16 consumer warps, regs 88/56). All correct;
H100 neutral (DRAM-bound). H200 verdicts from labs 130-132 (Oct 30). st.async posts (PSTA) are 5% slower: one barrier
update per lane. Related: sm-issue-bound, h200-judge-clock.

## sanitizer-false-positives

*compute-sanitizer synccheck flags two LEGAL raw-PTX patterns (and aborts the kernel); racecheck is unusably slow on big
prepare(); run sanitizers in-process*

Nov 4 (layer final48x robustness pass, compute-sanitizer 2025.3, sm_90a):
- synccheck "Divergent thread(s) in block": raised when converged warps execute the SAME named barrier (bar.sync id,
  count) at DIFFERENT PCs (warp-specialized joins, e.g. WGS WS_JOIN in wgs_xproducer vs consumers). Legal PTX; repro
  scratch/sync/bar_pc.cu. The tool then kills the kernel ("unspecified launch failure").
- synccheck "Missing wait": a thread arrives on mbarrier phase N+1 without having waited on phase N, even when a block
  barrier proves phase N complete (attn8g3 idx_bar prologue). Legal; repro scratch/sync/mbar_mw3.cu. A plain multi-round
  producer/consumer ring is NOT flagged (mbar_mw2.cu).
- racecheck: > 8 min in the layer's prepare() even with a --kernel-name regex filter (synccheck: 10 s); first unfiltered
  attempt crashed the tool front-end and left the target running orphaned (kill it).
- Driver: scratch/layer/sanlock48.py takes /work/.gpu.lock (fcntl) around prepare and each case itself, so other processes' kernels slip in between; filter with mangled substrings (rd::kern -> 2rd4kern).

*How to apply:* treat these two synccheck messages as tool-model noise for warp-specialized code; exclude the kernel
(--kernel-name-exclude) to keep checking the rest. Related: h200-lab-crash-tail, gpu-lock-and-hangs.

## scale-compression

*CSC = lossless 4-bit block-scale nibbles + exception lists (-4.86% bytes): A path via the loader warp (CSCL), W path
consumer-side with a 32-bit-smem helper (STACK 0); local +3.1% geo; many variants dead*

Oct 31: nvfp4.random_weights draws codes uniformly over all 16 patterns (only +-0 redundant: unusable) but block scales
are log-normal (log2 ~ N(7, 0.4), clamped [8, 448]): ~3.7 bits in 8. 98.7% of blocks have 64 <= sf < 256 -> nibble per
scale + exception list (~53 per 4096-scale stage, max 84; capacity 120). TASK.md allows lossless compression; prepare()
checks the fit and falls back (fits for weight seeds 5252, 1, 777, 31337).

Winners (local H100): A path CSCL = the loader warp expands each stage in place (full barrier = pure landed, per-slot
"expanded" barrier, spin wait; bitwise = base): bs16/32 -4%, bs8 -3%, bs1 ~0. W path = consumer-side expansion +
per-warp patch through a slot-tail scratch, written with 32-bit shared addresses: -3.5% (an 8-byte stack frame from a
lambda-captured pointer had cost 1.5%). sub_v172ic: geo +3.1% vs v155h on all six shapes. Dead: consumer-side A
expansion (patch round trip 1.5-4%), CSCL2 (separate scales copy), suspend-hinted loader waits (+2% bs1), CSCX expander
warp (all its work on one SM sub-partition), CSCP (STACK 16), CSC5 (5-bit, worse).

*Why:* bytes are the only hard lever left on the A path; the W consumer is sensitive to every extra instruction.

*How to apply:* check `scratch/resuse.py` (STACK + STL/LDL) for every external variant before timing; keep consumer
instruction streams minimal; validate with scratch/csc_check.py (bitwise), hybcheck, freshstress. Related:
stack-frame-confounder, decode-limits, h200-dram-rate.

## serial-chains-critical-tail

*Unrolled per-route loops with `if (k < E)` compile to serial dependent chains (BSSY/BSYNC per route); on a call's
critical tail they cost ~1 us. D1_CRED fixed D1K's combine (-3% d1)*

Nov 2: the H200 end-game trace (tools/mkprobe.py --egprof: D1_TRACE + D1_WEND + D1_EGPROF) showed ~1.02 us from "combine
inputs all seen" to "combine done" in D1K, unchanged by warming the code (D1_CWARM2). SASS: the post-poll `for k <
MAXE(8): { 5 x shfl_xor; if (k < E) ... }` ran 8 serial 5-shuffle chains with BRA.DIV / BSSY-BSYNC between routes (~1500
cycles) even at E = 2. D1_CRED (x-outer / route-inner lockstep butterflies, 4 routes when E <= 4, bitwise-identical)
gave native -2..-3% on d1; scored v237 d1 3.316 (best ever). The poll loop had the same shape (route k's loads consumed
before route k+1's issued: E round trips per poll): D1_CPOLL3 (loads first, predicated on k < E, then the checks)
-0..-1.6% natively, growing with E.

*Why:* ptxas does not hoist loads or interleave independent chains across `if (k < E)` regions of an unrolled route
loop; the result is latency, not issue, so ncu/issue-based reasoning misses it.

*How to apply:* for any once-per-call tail or poll loop over routes/slots, read its SASS for per-route BSSY/BSYNC with
dependent SHFL or LDG->use chains; restructure as "all loads / all shuffles first (predicated), then use". Measure such
tails with in-kernel gtime stamps (EGPROF), not by eye. Related: cold-tail-code, smem-generic-store-s2r,
d1k-lean-kernel.

## setmaxnreg-pool

*setmaxnreg.inc only takes registers released by setmaxnreg.dec in the same CTA; over-asking hangs the GPU (no error)*

Nov 1: OKC_SMR (tools/patch_smr.py) on the external WGS kernel (640 threads launched at 96 registers): consumers inc to
120 with the producer warpgroup dec to 32 HUNG every launch (GPU at 100%, no output, hybcheck killed by its timeout).
The inc blocks until the CTA's pool has the registers, and the pool holds only what dec released: 512 consumer threads x
(C - 96) <= 128 producer threads x (96 - P). C = 112 with P = 32 works (96/96).

*Why:* a whole hybcheck timeout (13 min of shared GPU time) went to a silent deadlock; ptxas accepts any value.

*How to apply:* check inc total <= dec total before building any setmaxnreg variant; always run new kernels under
`timeout` with unbuffered (`python -u`) progress output, never piped through `tail`. ptxas does allocate the inc region
up to the new cap (max register index in SASS rises), so verify that too. Related: w-path-register-ceiling,
gpu-lock-and-hangs.

## slice-fused-tail

*Slice-fused small-batch kernel (SF1, var/sf1/) removes the W13->W2 handoff but its y-reduction tail costs as much;
shelved Oct 31*

Oct 31: SF1 (each CTA computes its own h slice, then W2 over the matching K-slice, bulk-reduces partial y with
cp.reduce.async.bulk add.f32, last CTA does norm + combine) was built and verified (40/40 + graph checks), but on the
H100 it is slower than the A path (2 / 3 experts raw: 32.6 / 42.7 vs 27.2 / 36.2 us). Its tail (reduction completion +
arrival ~1.5 us, one-CTA final ~2.6 us after making every load independent; first version 8.7 us latency-bound) and the
static split's end spread (2.3 us) cancel the ~1.7 us handoff it removes. Also learned: mma.sync bf16 keeps subnormal A
inputs exact (scratch/subn/t.py), but the A loop's KPERM scale sharing (one scale pair per 4 words) makes a post-MMA
FFMA scale strictly worse.

*Why:* the trade is fundamental: either exchange h (handoff) or reduce y (tail); both are global dependencies.

*How to apply:* do not revisit split-K / slice-fused designs for d1 unless the reduction tail can drop below ~1 us; d1's
H200 fixed cost (~8.5 us vs 4.4 on the H100) needs H200 traces (lab d1x2 / d1 / d1x4 shapes) before more work. Related:
per-us-leverage, per-unit-sync-cost, phase1-b-loads.

## sm-issue-bound

*Decode is ALU-issue-bound (~20 cyc/word); A+W co-residency gains only 5-9%; A16 costs +38%/word; predicated-off HMMA
still costs ~5 cycles*

Measured Oct 28 on H100 (static smem replicas, same SM as H200):
- bench/awconc.py: A loop (decode + mma.sync) on WG0 and W loop (decode + RS wgmma) on WG1 of one SM run at 56-59% and
  73-84% of their alone rates -> 1.05-1.09x combined vs time-sharing. Co-resident A/W consumer groups: dead.
- bench/a16pred.py: A8 stage_mma 21.8 cyc/word; adding a second mma.sync per word 30.0 (+38%); the same behind a
  run-time `if (two)` with two = false still 27.2 (predicated HMMA costs issue cycles). A16 in any form: dead.
- bench/aproto.py: the A path's ring/post/reducer protocol adds only ~6.5% to stage_mma (1541 -> 1641 cyc/unit).
- bench/wproto.py: W-stage barrier protocol + drain add 0-8% in the replica; pipelined release is worse.
- Decode = a0 LOP3 2 + a1 SHF+LOP3 4 + a2 4 + a3 LOP3+IMAD+LOP3 6 + 4 HMUL2 4 cycles; no layout lets every group use one
  rotate + AND (translates of {0,1,2,9} do not tile Z16).

*Why:* a day of ideas (co-residency, A16, scale-on-accumulator, post batching) all hit the same issue-bound decode.

*How to apply:* do not spend time on schemes that add per-word instructions or rely on overlapping two decode streams;
remaining levers are fixed overheads, scheduling, code size and DRAM-side effects. Related: decode-limits,
judge-like-routings.

## sm-response-queue

*Any load (and any DSMEM push from a cluster peer) an SM receives waits behind that SM's in-flight TMA bytes (per-SM
FIFO): latency ~ 0.66 x in-flight / per-SM BW; 72 KB in flight already saturates DRAM*

On H100/H200 in this kernel, every non-TMA fetch an SM makes while its ring has weights in flight (instruction cache
misses, B-fragment rows at expert switches, the inter rows at the W13->W2 handoff, cp.async constants) returns only
after a large part of the SM's in-flight TMA bytes. Evidence (2026-10-26): requesting all 4 ring slots at the routing
(EARLY4) delayed every warp's post-barrier code by ~3.5 us.

Measured directly (bench/depth_lat2.py, H100, 132 SMs streaming, probe warp loads one line every 1.5 us): L2-hit and
DRAM-miss probes take the SAME time, proportional to in-flight bytes per SM (~29 ns/KB): 144 KB (36 KB x 4) 4.2 us at
3.017 TB/s; 108 KB 2.8 us at 3.053; 72 KB 1.6 us at 3.005; 54 KB 1.2 us; 36 KB 0.65 us but only 2.88 TB/s (-4.5%). L2
bulk prefetch ahead of the TMA (cp.async.bulk.prefetch.L2) only loses bandwidth.

*Why:* explains startup, handoff and switch stalls that looked like "cold code" or "slow L2"; the ring kept twice the
in-flight bytes DRAM needs. *How to apply:* cap in-flight bytes per SM (not ring size: DEPTHF flag in sub_v114 waits for
stage n-K to land before issuing stage n), and issue latency-critical fetches before the weights. H200 has ~1.4x the
per-SM rate, so check its curve before choosing K. See tail-clearing-stores, h100-vs-h200-proxy.

Oct 31: the pure-stream per-SM rate asymmetry (24 fast SM ids 32-43, 78-87, 126, 127 on both our H100 and the judge
H200, up to 1.3x the mean) does NOT carry into the kernels: weighting the external WGS ranges by it (OKC_SMW) was
monotonically worse (+1.8 / +6.6 / +12.1% for alpha 0.3 / 0.6 / 1.0). Do not rebalance by measured stream rates.

Nov 2: also for data PUSHED in by a cluster peer: DSMEM st.async / peer-issued bulk copies into a streaming SM wait
behind its in-flight TMA bytes and arrive LATER than the SM's own L2-hit load (bench/dsmem_fifo.py: 1.8 / 4.7 / 7.6 us
at 72 / 144 / 216 KB in flight vs 0.7 / 1.7 / 2.8 own). Helper-SM / cluster-push designs cannot bypass the FIFO.

Nov 2 (W path, external kernel, judge_local vs v242; grid 80 = H200-like): the 3-slot weight ring is the optimum both
ways. 4 slots for a bs<=32 build (W32) +0.7 / +1.7% (grid 80 / native); 2 slots (NS2) native -1.0 / -1.1% at bs32/128
(shorter boundary round trips) but grid 80 +4.8 / +7.2 / +8.6%; holding each segment's 3rd stage until the deferred
flush is out (BSHAPE) grid 80 +17-18%. Overlapping serialized round trips without touching the stream depth does work:
pipelining the split-unit finisher's read-back (FINPP) grid 80 -0.4 / -0.8 / -0.5%. Batching the x producer's per-stage
doneAs polls into one snapshot (XSNAP) was neutral (those polls are hidden by its lookahead).


**Nov 4 correction (attention-problem work microbench, scratch/coresid/l1tma.py in their dir, local H100, 200 KB smem,
192 KB TMA in flight):** plain register loads that HIT L2 are NOT held by the stream (345 -> 377 cycles); L1 hits stay
63-82 cycles. What waits behind the SM's in-flight bulk bytes: (1) any async copy into smem (cp.async / LDGSTS, a small
TMA: ~6 us at 192 KB), completing in order behind the bulk copies; (2) a warp's own later plain loads while that warp
has a pending cp.async (4,507 vs 382 cycles); (3) DRAM misses under a saturated DRAM (queueing, ~in-flight/BW) -- the
depth_lat2 "L2-hit" probes above were probably evicted by the un-hinted stream, i.e. DRAM misses. A load to a line with
a pending cp.async.ca merges into that miss (the L1 touches LTOUCH/HTOUCH can make B loads SLOWER). **How to apply
(new):** latency-critical loads: plain ld.global from a warp with no pending async copies, rows kept L2-resident
(evict_first weights / evict_last rows); never warm L1 with cp.async under the stream.

## sm90-l1-prefetch

*prefetch.global.L1 and cp.async.cg do NOT fill L1 on H100/H200; ld.global.ca and cp.async.ca (16 B, fire and forget)
do*

On sm_90 (H100/H200), `prefetch.global.L1` does not leave lines in L1: 16 x LDG.128 per lane take ~990 cycles after it,
the same as after `prefetch.global.L2`, vs ~344 after a real `ld.global.ca` of the same lines (bench/l1pf.py). A real
cached load by another warp of the same CTA does produce L1 hits (bench/l1pf2.py), also under a concurrent TMA stream.
bench/l1pf3.py (2026-10-26): `cp.async.ca.shared.global ..., 16` into a scratch smem target by another warp also fills
L1 (later load ~354 cycles idle, ~430 under the weight stream vs ~2900 cold); `cp.async.cg` does not (~800 / ~2900).
cp.async.ca needs no registers, so it is the cheap way to warm L1 ahead of a consumer.

*Why:* the loader used prefetch_l1 for B rows for many versions, and HTOUCH (sub_v111..v115) used the .cg helper
cp_async16 while its comment said .ca -- both were no-ops for L1. The scratch target must be its own buffer: using a
live array (S.cdiff, cta_range scratch on W shapes) as the cp.async destination corrupted the schedule and hung. *How to
apply:* use cp_async16_ca (sub_v115) for L1 touches, one 16-B chunk per 32-B sector, into S.tscr; never rely on
prefetch.L1 / cp.async.cg for L1. See h100-vs-h200-proxy, sm-response-queue.

## smem-generic-store-s2r

*A generic-pointer store to shared memory in a hot loop (e.g. `*(volatile int*)&M.x = v`) can compile to S2R SR_CgaCtaId
+ LEA every iteration on sm_90; hoist a 32-bit shared address and use st.shared*

Nov 2: D1K's consumer warp 0 wrote its progress word with `*reinterpret_cast<volatile int*>(&M.dq) = q` once per unit.
SASS: `S2R Rx, SR_CgaCtaId; MOV; LEA` (shared-window base recomputed) on every unit, on the pacing warp. Replacing it
with `st.shared.u32 [dq_s]` (dq_s = smem_u32(&M.dq) computed once) = D1_DQA: grid-80 -3.3% on d1 alone. The combine's
poll loop re-read `slots[k]` the same way per route per poll (D1_CHOIST: hoist, -1.7%).

*Why:* non-uniform S2R is slow and sits on a warp that paces the whole CTA (the slowest consumer warp gates the ring).
The S2UR (uniform datapath) form seen in the A path / W path setup code is cheap and was not worth touching.

*How to apply:* after any change to a hot loop, grep its SASS for `SR_CgaCtaId` inside the loop span (cuobjdump -sass;
also check poll loops on the end-game critical path). Emulator gains for such instruction removals transfer to the H200
at roughly half size (D1_LEAN: grid 80 -1.8%, H200 -0.7..-1.3%). Related: sm-issue-bound, code-footprint.

## stack-frame-confounder

*any STACK>0 (noinline call, spill, addressable kernel params) in the external WGS kernel costs 10-37% everywhere; check
cuobjdump -res-usage before trusting a variant's timing*

A variant of the external WGS kernel that gets a stack frame (a __noinline__ device function or a spill: XREL's release
warp 280 B, XSENT noinline loop 296 B, GATHB=16 232 B, FIN2 8 B) runs ~10% slower on every shape and its CTAs start 1-2
us later. XREL v2's "+8%" (Oct 30) was this, not its fence: inlined it is neutral.

*Why:* at the 96-register cap the frame turns into local-memory traffic and ABI overhead across the whole kernel.

*How to apply:* after building any external-kernel (or our kernel) variant, check `cuobjdump -res-usage <so> | grep
STACK` (builds in /root/.cache/torch_extensions/py312_cu130 inside the okc container); use __forceinline__ for new
helpers; treat STACK > 0 results as invalid. Related: w-path-register-ceiling, gpu-fence-cost.

Oct 31 additions: a pointer computed outside a [&] lambda and used inside it can become a stack slot (W-CSC scratch
pointer: STACK 8); 64-bit generic pointers cost registers at the 96-register cap -- use 32-bit shared addresses with
inline ld/st.shared (fixed CSC+MS1 / CSC+EARLYW spills). scratch/resuse.py checks a hybrid's external build (STACK +
STL/LDL count) before timing anything.

Oct 31 (SMW): kernel parameters become a local-memory copy (STACK = most of sizeof(Params)) when (a) an array inside the
by-value Params is indexed with a run-time index (STACK 1000, +25..37% on every routing) or (b) a __noinline__ function
that takes `const Params&` actually reads a field (STACK 304). Fixes: tables in `__constant__` memory set by
cudaMemcpyToSymbol; pass the needed scalars to noinline helpers by value; keep searches/loops out of the consumers'
inlined loop (it sits at the 96-register cap: a binary search there spilled, STACK 360).

## startup-lessons

*What worked / failed for kernel start-up and L2 hints (Oct 31): mask-only early TMA wins, count-based in-warp variants
lose, more in-flight bytes before dependent loads lose*

- Early first-unit TMA from the routing mask alone (FASTD1, bs 1; IDXORD index order for bs <= 8): -3% d1 locally,
  bitwise identical. Variants that count routes in warp 0 first (bs 2-8, bs 9-32 / MPASS) LOST (+0.5..+1.2%): extra
  loads + match_any rounds on cold code cost more than the earlier TMA saves.
- Any scheme that puts more weight bytes in flight before latency-critical loads loses (AEARLY A-slot early release
  +2-3% H200; XFAST external kernel +1.7%): those loads queue behind the TMA bytes in the SM's response FIFO.
- L2 hints: evict_normal for the units of experts streamed more than once (MPL2: MPASS passes) wins locally (bs32
  -2.3%); for the external kernel's 64-token chunks (XL2) it only wins at >= 3 chunks.

*Why:* these were cheap to test and are easy to re-try by mistake. **How to apply:** keep start-up fast paths
branch-light (mask / ballot only); never add in-flight bytes ahead of dependent loads. Related: sm-response-queue,
public-kernel-hybrid.

## tail-clearing-stores

*The kernel tail's 2-3 us were the combine's sentinel-clearing stores, not cold code; deferred restore (v107) fixed it*

The 2.5-3.5 us between the last unit and kernel end (every shape, H200) was mostly the combine's sentinel-clearing
global stores (16 B per lane at 32 B stride), not cold instruction fetch: a dry warm-up pass (v106) did not help,
removing the stores did. v107 (2026-10-26) double-buffers inter/zbuf by call parity and lets the next call's helper
warps restore the sentinels mid-call; H200 lab41: -1% to -5% on every shape.

*Why:* fine traces with per-step timestamps beat theorizing; "cold code" was the assumed cause for weeks. *How to
apply:* before attributing a stall to cold code, time the block warm (second pass) and with its stores removed. Labs
against a v107+ base need variants sharing its buffer protocol (lab-base-buffers).

## tma-copy-granularity

*splitting a 36 KB weight bulk copy into 4.5-9 KB copies costs 1.6-3% (D1K, H100 paired); sub-unit barriers to overlap
compute with arrival lose*

Nov 3 (D1_SUB4, tools/patch_d1sub.py, paired lab sub_d1ab3, local H100 native, 300 reps): a D1K unit issued as 8 x 4.5
KB bulk copies on 4 barriers with consumers starting per quarter: x0.980; the same 8 copies with every barrier waited
before the math (no overlap): x0.970; 4 x 9 KB copies: x0.984. The copy split itself costs 1.6-3%; letting warps compute
while a unit streams in recovers only ~1%.

*Why:* per-copy cost in the TMA / memory path outweighs the end-of-stream overlap (the D1K tail is not "last unit's
compute after its last byte").

*How to apply:* keep weight TMAs at full 36 KB units/stages; do not retry sub-unit barriers or finer copy splits on D1K,
the A path or the W path. Related: sm-response-queue, d1k-paired-only, startup-lessons.

## trace-smem

*Global-store trace stamps inflate startup timelines by 0.3-0.7 us; use -DTRACE_SMEM (v143+) and keep tools/mkft.py in
sync with the source*

MOE_TRACE stamps used to be global stores; a later release arrive / expect_tx by the same thread waits for them, so
every fine startup trace before Oct 28 13:00 UTC was inflated by ~0.3-0.7 us (e.g. ids issued 0.54 -> 0.22 us). sub_v143
adds -DTRACE_SMEM (stamps in a 1 KB static shared buffer, copied to g_trace at the kernel end). Accurate H100 startups:
d1x2 early TMA 1.7-2.0 us (build_order's cold 32-shuffle rank loop 0.45 us); J256 ids 1.5 (1.0 with IDS8), count 2.6,
build_order to 4.1, cta_range_body 4.1 -> 6.05 (2 us cold), first TMA 6.3, data0 9.5 us.

*Why:* a whole afternoon of startup reasoning rested on inflated stamps, and a BOWARM test silently ran a stale mkft
copy (mkft's anchors failed on a changed signature, the old sub_v143ft.py was reused).

*How to apply:* add -DTRACE_SMEM to every MOE_TRACE lab variant; after any source change rerun `python3 tools/mkft.py
sub.py sub_ft.py` and check it printed "wrote" before tracing. Related: cold-code-fifo, code-footprint.

## w-path-end-start-patches

*Nov 1 W-path (external WGS kernel) start/end patches TRF, XS, EPIPRE, EPISS all lost on the H100 proxy; why*

Nov 1 (UTC morning), each a patch tool in tools/ that adds an OKC_* flag (default off) to a hybrid's _X_CUDA_SRC:
- TRF (patch_trf.py, token-ready final, no grid barrier): +0.4..+1.4% local. Phase B's stream-K split units are finished
  at the END of the CTA holding stage 0, so jobs complete only when whole CTA ranges do; most tokens wait for late jobs
  anyway, and per-unit phase-B GPU-scope releases slow phase B (H100 fence ~11 us under the stream).
- XS (patch_xs.py, consumer-built first x tiles + gather loads before the weight producer starts): +0.7..+0.9%; the
  start-up load batch doubles in duration (4.6 -> 9 us), stage 0 starts later. Same verdict as XFAST (Oct 30).
- EPIPRE (patch_epipre.py, epilogue constants loaded at segment start): neutral (+0.07%).
- EPISS (patch_episs.py, route sums of squares in the phase-B epilogue, one-pass final): +0.1..+1.6%; the final right
  after the barrier still costs ~1.7 us per L2 round trip per token, so the pass structure is not the cost.
All five (with XFIRST) go to the H200 in sub_xlab53 because the H100 prices GPU-scope releases ~10x the H200.

*Why:* the W path's start (gather chain) and end (final after the barrier) are latency-bound in ways that local
micro-restructuring does not move; balance (phase-end spreads of 9-13 us med->max on the H200) is the bigger lever.

*How to apply:* do not re-try these; prefer structural balance changes (PBP: dynamic phase-B tail, patch_pbp.py) and
judge them on the H200. Related: h200-emulation-grid, gpu-fence-cost, startup-lessons. H200 (xlab53, Nov 1 16:00): xf1
+0.10, xs +1.02, trf +0.95, episs +4.00, episs2 +3.94, xfess2 +4.04%: all dead. Nov 2 (local, H100 native + grid 80),
also dead: FINB16 (bf16 y + read-once final pass: 0..+1.35%), OOOB (phase-B stages in readiness order inside segments:
neutral/worse; most CTAs have 1-2 phase-B segments per warpgroup), a slim bs<=32 build with fewer n-tile variants
(patch_ftt.py FT_T 32: +1%). The end is set by phase-A lateness (PBAW note in RESEARCH.md), not by the final pass's
reads or segment order.

## w-path-final-pass

*The external W path's post-barrier final pass costs 2.6-3.1% of W time on the H200 (xlab64 x32), but every restructure
tried loses (FIN2, FINC, EPISS, FINB16, PFIN pre-barrier variants)*

H200 xlab64 (Nov 2): removing the final pass (x32, timing only) saves bs32 3.7-4.1, bs128 2.6-4.9, bs256 5.1-6.6 us.
Grid-80 emulation exaggerates it at large bs (80 CTAs -> ~3 tokens per CTA).

Tried and dead: FIN2 / FINC / EPISS / FINB16 (Oct 31 - Nov 2), and PFIN (tools/patch_pfin.py, Nov 2): finalizing each
token before the grid barrier once its routes' phase-B jobs publish completion. Per-unit doneB releases cost ~1% of W
time by themselves; per-CTA publishing (one fence after the CTA's phase B) leaves every job incomplete until its slowest
contributing CTA ends (stream-K spreads each job over many CTAs), so finals still bunch at the end; early finals' L2
reads also slow the late CTAs. All variants +0.8..+1.7% under grid 80.

*Why:* the final's cost is latency after the barrier on the critical path, and any per-unit publication costs more. *How
to apply:* do not retry token-level overlap of the final with phase B; a win would need the norm's sums of squares
without extra per-unit work AND without per-unit releases. Related: cold-tail-code, gpu-fence-cost.

## w-path-h200-timeline

*H200 W-path stage-completion timeline (Nov 3): body ~4.1-4.4 TB/s, deep A->B transition dip, periodic synchronized
unit-boundary dips; 120 CTAs only +2% (mostly DRAM-bound); EREL/PFL2/W32-4slot dead*

Measured Nov 3 on the H200 (xlab81-84, tools/mkxlab.py with the fixed useg view + stage-completion timeline):
- Grid absorption (bs32): 126 / 120 / 112 CTAs instead of 132 cost only +0.7 / +1.9 / +4.3% (a per-SM cap would give
  +4.8 / +10 / +18%): the W path is mostly DRAM-bound; isolated per-CTA pauses are ~75-80% absorbed.
- Timeline (bs32/24): no consumer stage before ~8 us; body mean 4.06-4.22 TB/s with peak bins 4.5-4.8; the A->B
  transition is a near-zero dip of 2-4.5 us-equivalent at every seed; shallower dips every ~16-18 us = unit boundaries
  synchronized across CTAs (with REORD every CTA's partial units sum to the same length mod 16).
- Dead on the H200: EREL (free the weight slot before decode) +0.6-1%, PFL2 (L2 prefetch ahead) +10-15%, W32 with a 4th
  weight slot neutral; GLW / RWARM do not move w-tma0 much and the start is not on the critical path; PBRT (phase as
  run-time value, -21% SASS) +0.35%; JOBC (per-job start cost in stream-K) +-0.15%; XREL release warp +0.05..+0.29%.
  Kept: w32n3 (bs <= 32 build with 32-row x slots, 3 slots) ~-0.5% d32 -> sub_v277.
- A path vs W path (plab1, H200): A wins bs8-20 (bs16 by 6.5-7%), W wins bs24/32; per routing the winner flips with the
  hottest expert's token count (+-9% at bs32).
- Offline stream-K model (scratch/streamk_model.py) predicts per-CTA phase-A ends (corr +0.7-0.8) but time-proportional
  cost tables already lost on the H200 (xlab28 hAm +2.9%): do not chase the phase-A spread.
- The mkxlab useg view was (G,4,32,8) vs the kernel's 16 segments/warpgroup until Nov 3: older per-CTA useg numbers
  covered only even CTAs (warpgroups 0/2).

*Why:* the remaining W-path loss is synchronized events (A->B transition, unit boundaries, start, final), not per-SM
stream caps or ring depth.

*How to apply:* only structural changes to the synchronized pauses are left (cheap fixes — PBRT, XREL, JOBC, EREL — all
measured neutral); deferring phase A's final flush into phase B can deadlock (own doneAs). Do not spend H200 checks on
in-flight depth or start-up ordering again. GRID:n lab variants need their own scratch AND crash at bs128+ (module-level
per-grid state): use them only at bs <= 32. Related: sm-response-queue, cold-w-code, code-footprint.

## w-path-register-ceiling

*The consumer region runs at the 224-register setmaxnreg ceiling; any W-loop change that adds live registers makes ptxas
spill in OTHER paths (A loop, N16 loop) and slows them 15%+*

lab120 (Oct 29): WPIPE (pipelined W stage loop, sub_v147) made N32 W stages 6-8% faster (831 -> 777 ns) but N16 units
15-17% slower (665 -> 766 ns) and v16 +2.4% overall. Cause: with WPIPE's extra live registers (next stage's codes plus
two commit groups in flight across the back-edge) ptxas spilled 12-292 B elsewhere in the kernel, including right after
the A loop and around the N16 (WMMA16) loop. The plain build has zero LDL/STL.

*Why:* the A loop, all W variants, epilogues and the combine are inlined into one consumer region capped at 224
registers by setmaxnreg; ptxas allocates for the worst path and spills long-lived values globally.

*How to apply:* for every consumer-path change, compile the FULL build (tools/cubin_size.py prints ptxas spill warnings)
and `grep -c 'LDL\|STL'` the SASS (tools/sass_dump.py); only lab variants with zero spills. Shrinking commit groups
(WPIPE_GS=2 for N32, 1 for N48/N64) removed WPIPE's spills. Related: sm-issue-bound, cold-w-code.

Nov 1: the EXTERNAL WGS kernel (18 warps/CTA -> 96 registers) has the same kind of ceiling for wgmma depth: any pipeline
with more than one commit group in flight (wait_group 2/3, 4 fragment sets; even 1-step groups) makes ptxas report C7511
("wgmma.mma_async instructions are serialized due to insufficient register resources") and put DEPBAR 0x0 after EVERY
HGMMA in the kernel. Check `cuobjdump -sass | grep -o 'DEPBAR[^;]*' | sort | uniq -c` (the good build has 'gsb0, 0x1'),
and compile cuda.cu with -Xptxas=-v for C75xx before timing any W-loop change.

## w-path-start-cold-code

*XMOE/W-path launch start is cold-instruction-fetch bound; skipping routing+gather (XPREP) moved the first weight TMA
only ~1 us (d32), not 4.6*

Nov 4 (scratch/layer/build_xpre.py + scratch/xpre_bench.py, layer d32/v16/v32 histograms): a "tables precomputed" XMOE
(routing image + xA from a prep kernel) reaches its join at 1.8 us instead of 4.6, but the weight producer's first TMA
only moves 5.1-5.4 -> 4.1-4.6 us, uniformly over all CTAs: ~2.5 us of cold i-fetch of the producer loop after the join
(today hidden under the gather). Savings: d32 0.5-0.96, v16 ~0, v32 1.9-3.1 us (native / grid 80); a 32-lane stream-K
range computation did not help. The layer dropped it (needed >= 2 us at d32).

*Why:* every kernel's first ~2-4 us include fetching its code from DRAM (cold L2 between replays); moving work off the
start only pays if the next code on the critical path is already warm.

*How to apply:* don't expect start-up restructuring of the W path (or the A path's routing pass) to pay more than ~1 us;
measure DBG2 w-tma0 / joined stamps before building. Related: cold-code-fifo, code-footprint, startup-lessons,
w-path-h200-timeline.

## w-path-transition-dead-ends

*Nov 3 local labs: W-path epilogue bound ~1.3% (EPI0), cold 64-bit divide CALL fix (CTAOF) and phase-B stage reordering
by phase-A readiness (BPERM) are dead*

Nov 3 (06:40-08:30 UTC, local H100, sub_xlab92-94, grid 80 + native, v277 base):
- EPI0 (timing only: wgs_epi_tile returns at entry): removing ALL unit-epilogue work gains only ~1.3% (grid 80
  -0.4..-3.0%, native 0..-1.3%). An epilogue warpgroup / offload can recover at most about half: not worth it.
- CTAOF (wgs_cta_of's 64-bit divide = CALL to a subroutine at the far end of the 370 KB W module): replaced by a float
  guess, neutral; the A->B gap (grid 80 med 1.2-1.6 us) is not cold-divide code.
- BPERM (phase-B K-stages streamed in the order their phase-A inputs complete, per-job nibble permutation computed by
  the consumers at start-up): +0.6..+2.0% WORSE; the first-B wait1 tail did not shrink.
- D1K traces (dev/d1k_test.py --flags=... --trace; note --flags= syntax, a leading -D breaks argparse): native E=2 units
  done spread 2.46 us, red max -> comb end ~1.1-1.25 us (H200 lab164: 2.5-2.85), reducer ~0.32 us per unit.

*Why:* the W path's A->B transition and segment overheads are spread, small, individually-removable pieces; the phase
dependency order is not the transition cost.

*How to apply:* do not retry phase-B reordering or epilogue offload. Related: w-path-h200-timeline, w-path-final-pass,
cold-tail-code.

## w-stage-replica

*bench/wgsrep.py replica of the external W stage loop: decode and RS-wgmma issue serialize; registers / pipeline depth
do not help; in-kernel excess = per-segment flushes*

Nov 1: bench/wgsrep.py (exact WGS consumer stage loop on smem data; PIPE=1 adds the TMA ring protocol, DRAMW=1 streams
weights from DRAM; run grid 86 on the H100 for H200-like per-SM bandwidth). Cycles per 36 KB stage, static: N8 1454, N16
1625, N32 1860, N64 2377; wgmma alone 833 (N <= 16: ~13-cycle per-HGMMA floor), 1025 (N32), 2049 (N64 = tensor peak).
Decode and HGMMA-RS issue do NOT overlap (independent decode + wgmma = their sum). 96 vs 128 registers identical; 2
groups in flight -1%; GS=4 -4% only at 128 regs. DRAM-streamed at grid 86: N8 1866 (= H200 in-kernel), N16 1887, N32
2076, N64 2583; in-kernel exceeds that by 165-370 cycles (deferred flush in each segment's first stage).

Nov 3: SS wgmma (decode -> stmatrix into a shared A tile, SS wgmma; bench/wgsrep_ss.py MODE 5) is 2x WORSE (N16 3155 vs
RS 1628 cycles; stmatrix + proxy fence + warpgroup barriers alone 1937). Dead.

*Why:* a 2-warpgroup / setmaxnreg restructure was the planned big W-path project; the replica and H200 xlab57 (SMR
neutral, 2-3 groups in flight +2..6% worse) showed registers were never the limit.

*How to apply:* test W-loop ideas in the replica first (minutes, no H200 check); do not revisit register budgets, wgmma
depth or mma.sync for N >= 16. Remaining W levers: boundaries / flush (<= 1.5-2%, XNOREL bound), start, end. Related:
w-path-register-ceiling, setmaxnreg-pool, decode-limits. Ring protocol in the replica: +174 cycles / stage (x ring ~89,
weight ring ~85). MERGEF (one full barrier per slot for weights + x, tools/patch_mergef.py) saves ~31; GS4MAX (4-step
commit groups for NTT <= 2, tools/patch_gs4.py) compiles clean at 96 regs. Local xlab62: MERGEF+NOFENCE -0.70%,
+GS4MAX=2 -0.99%. H200 verdict pending (xlab62 / sub_v227).

Nov 3 23:10: TIME-SHARED hot/cold stages (scratch/wgsts.py: every warpgroup 1 N64 stage per k N8 stages, two accumulator
sets, weights from DRAM at grid 86) +15..+17% vs homogeneous (static +24..+27%): cold stages ~35% slower when
interleaved, ptxas injects C7519 warpgroup.arrive fences. Hot/cold pairing is dead in both forms (co-residency and
time-sharing); the bs256 hot-expert excess has no scheduling fix inside one CTA.

## wgs-cost-tables

*The external W path's WGSA/WGSB stream-K cost tables are tuned; refits lose 1.9-6.3% on the H200, and Nov 4's grid-80
'win' (wide-N -3% after EPITANH) lost +0.41% on the H200 too*

Oct 31: real-H200 per-CTA traces (xlab20) showed phase-A late CTAs as N8-only ranges with +12% stage sums, which
suggested WGSA over-charges wide N (table N16/N8 1.21 vs measured 1.067). The fitted table (xlab28) was +6.25% on the
H200, a midway table +2.9%; downward/upward refits were also worse in emulation (xlab26e/27e).

*Why:* per-CTA stage sums and per-N stage medians do not capture what the tables encode (unit boundaries, split fixups,
phase-B readiness ordering); the original authors tuned them on the H200 with a tuner.

*How to apply:* do not refit or hand-tune OKC_WGSA / OKC_WGSB; treat per-CTA stage-sum imbalance as noise for this
purpose. Related: h200-emulation-grid, judge-like-routings.

Nov 4 (xlab116): after EPITANH cheapened wide-N phase-A epilogues, WGSA N16+ x0.97 looked -0.2..-0.8% under grid 80 (two
runs) but was +0.41% on the H200 (x0.985 neutral; +WGSB N16/24 +0.53%). Grid 80 does not rank table changes.

Nov 5 06:00 UTC exception (decode layer, alygg77's XMOE runtime tables _XRTC): lowering ALL phase-A costs of the T<=48
bucket by 20 (uniform shift, tb unchanged) won locally (H100 judge-like routing, 8 seeds) AND on the H200 (ab379: d32
-1.0..-1.4 us both layers). Uniform phase-A shifts at T=128/256 looked similar locally. A uniform shift is not a refit:
it changes the A/B phase balance only, which seems to transfer where per-N refits did not. Nov 5 06:20: bucket 2 (T=128)
ta-20 also transferred (H200 v16 -0.6..-1.9 us); bucket 3 (T=256) ta-20/-24 LOST on the H200 (+4..5 us at v32 s)
although the H100 said -2.2..-2.7 us: at T=256 the H200 is consumer-bound, so H100 balance signals invert there. Phase-B
(tb) shifts were flat at T=32/128.

