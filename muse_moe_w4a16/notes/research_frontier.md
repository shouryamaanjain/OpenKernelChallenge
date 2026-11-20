# Research frontier: muse_moe_w4a16 (H200, NVFP4 W4A16 MoE), Oct 30 2026

Scope: web/GitHub research only. Nothing here was run on a GPU, except a CPU bit-simulation of one decode layout (B2).
Labels: **[measured]** = a number someone measured (source given). **[claim]** = an assertion without data.
**[analysis]** = my own reasoning, not tested. Our reference point: v150c = 2.3617 (d1 3.174, d16 2.100, d32 1.663, v1
2.332, v16 2.479, v32 2.707).

---------------------------------------------------------------------------------------------------------------------
## A. Ranked ideas (most promising first)

### A1. Benchmark, then port, the public vjeux/alygg77 W path for W-heavy shapes (v16/v32, maybe d32)
- **[measured, judge]** alygg77's public kernel is vjeux's base plus a "KPERM3" re-layout. Source: https://github.com/alygg77/okc-muse-spark-kernels (RESULTS.md,
  kernels/muse_moe_w4a16.py, Apache-2.0). vjeux's base is at https://github.com/vjeux/okc-2026 (muse_moe_w4a16.py, 179
  KB, Apache-2.0).
- Compared with v150c, their kernel is **+8.0% on v16 and +9.5% on v32**, equal on d1 and d32, and -2.5% on d16 and -4%
  on v1. Taking the better of the two on each shape gives a geomean of about **2.43**. Both sets are single judge runs
  (noise about ±1.5-2.5% per shape, plus about 1% between the sfo3 and sfo3c clusters), but an 8-10% gap on two shapes
  is outside that noise.
- What their W path does (read from the source; the WGS section starts near line 1805 of vjeux's file):
  - For M >= 17, one 16-warp build (`OKC_NW=16`, 544 threads, 96 registers) runs *every* job as RS-wgmma `m64nNk16` with
    N = 8 x n-tiles (N = 8..64), even 1-token experts. There is no separate A path in that build.
  - One unit = 256 rows x full K, as 16 stages of 256 K. A stage is 36 KB. Each of the **4 consumer warpgroups** owns 64
    rows (9216 B per warpgroup per stage) and waits on its own barriers, so the warpgroups drift apart instead of moving
    in lockstep.
  - Each warp loads its stage's codes into registers with `uint4` loads (4 k16 steps per load group) and **frees the
    weight slot as soon as the last load group is in registers** ("every code and scale of this stage is in registers:
    weights slot free"). x has its own 3-slot ring, freed when the stage's last wgmma retires.
  - Commit groups are 2 k16 steps (`GS=2`) with `wait<1>` and double-buffered A fragments. GS=4 makes ptxas serialize
    (warning C7512) at 96 registers.
  - Stream-K: work is split by cost-weighted stage ranges. A unit that spans 2 CTAs adds its partial sums with
    `red.global.add.v4.f32` into a fixup slot, and a designated finisher runs the epilogue.
  - Jobs are capped at 64 tokens (`OKC_FT_T 64`), so hot experts are still re-read once per 64-token chunk. M <= 384 is
    one launch (`CHUNK_TOKENS = 384`).
  - Tuned relative cost per stage by n-tile count (N8..N64). Phase A (W13): 112 135 140 158 173 185 200 207. Phase B
    (W2): 100 104 115 123 132 144 156 174. So N64 costs only about 1.8x N8. Our W units measured N16 1.17x, N32 1.44x,
    N48 1.64x, N64 2.1x of an A unit.
  - KPERM3 (alygg77): K is permuted inside each 256-K stage so that one decoded scale pair serves step j of all 4 load
    groups. **[measured]** Their decode loop went from 20.12 to 18.44 instructions per word, and the judge moved d32
    +2.6%, v16 +3.9%, v32 +3.1%.
- Cheapest decisive test: put alygg77's file into your lab as a variant (it is a complete submission) and time it on
  J128, J256, W16a, W32a, W48a and J32 against v150c in the same run. If it wins on W shapes there, port its W path for
  bs >= 128 (and check bs 32). Their decode is no cheaper than ours: the same 7-ALU dq4, and 18.44 instructions per word
  in their wgmma loop. Compare that with our W loop's count, not with our A loop's 13.8. So any gain must come from
  structure: 4 independent warpgroups, 256-K stages, early slot release, N in steps of 8, stream-K.
- Risk: a large port; code-footprint cost (your memory notes say SASS size is first-order on the H200). Credit them
  (Apache-2.0). alygg77 did the same with vjeux's code.

### A2. A path: copy each warp's code slice into registers at unit start, then free the ring slot at once
- **[analysis]** If the A consumer frees a 36 KB slot only after `stage_mma`'s last LDS (near the unit's end), then in
  steady state about 3 of the 4 slots are in flight (~108 KB/SM). If each warp first loads all of its slice into
  registers (4 KB per warp = 32 regs/thread for codes + 4 for scales; 8 x LDS.128 per lane) and then arrives on the
  empty barrier, about 4 slots are in flight (~144 KB) with **no extra shared memory**. vjeux already does this in his W
  path (A1).
- Why it should help **[measured, ours]**: the H200 wants more bytes in flight. The bare TMA ring ran 36 KB x 4 at
  4.30-4.56 TB/s, x5 at 4.54-4.67, and 73 KB x 3 at 4.85. HALFTMA (fewer bytes in flight) lost 2.7-6.1% on every A
  shape. Steady A items take 1.10-1.12 us (about 4.35 TB/s) against about 1.06 us at 4.6 TB/s. **[measured, alygg77]** A
  ring that is consumed before each refill drops to about 60-64 GB/s per SM, against 140-160 for a bare ring.
- Expected: 0-4% on d1/d16/d32/v1 if A-only builds have about 36 free registers. B and code loads would wait behind more
  in-flight bytes (your ~29 ns/KB FIFO), so check the expert-switch items in the IT2 traces. First check where the A
  slot's empty arrive actually sits today.

### A3. Stop re-reading weights for experts that need two passes
- **[measured, ours, H100 regression]** An extra MPASS pass costs about 9 us (a full DRAM pass), except "where the
  passes' units happen to align across CTAs (L2 hits, 4-5 us)". At d32 the median rep has one extra pass (about 6 us).
  At v32 the hot expert has about 86-97 tokens, which means 2 W passes. **[measured, alygg77]** "The split 16-token
  expert reads its weights twice (7.7 to 11% of the bytes). Byte floors are about 90 us with the second read and about
  84 us without."
- Option (a), no clusters: schedule the two passes of each unit on a CTA pair at the same position in their schedules,
  so the second TMA merges with the first one's in-flight L2 miss or hits L2. Use an evict_normal (not evict_first) hint
  for the leading copy. Option (b): 2-CTA clusters with TMA multicast. The tensor-map form
  `cp.async.bulk.tensor.Nd.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster` is in CUTLASS
  (cute/arch/copy_sm90_tma.hpp, lines 642-758). One DRAM read lands in both SMs, and each SM runs the unchanged 8-token
  A loop on its own column half. alygg77 measured that the H200 fits 66 clusters of 2 at about 200 KB of shared memory
  per CTA.
- Expected **[analysis]**: d32 -2..-5%, v32 -1..-3% (DRAM bytes; the decode still runs on both SMs). Under (b), the
  paired CTAs must keep matching slot timing for the multicast units.

### A4. W path: N in steps of 8 (n24/n40/n56), and one pass for hot experts up to N=128
- **[measured, Luo et al., H800, FP16 inputs, FP32 accumulate]** RS wgmma has 16 cycles latency at N32, 32 at N64, 64 at
  N128 and 128 at N256, so tensor time grows linearly for N >= 32. Above 16 tokens, classes in steps of 16 waste up to
  47% of the tensor work (17 tokens -> N32), steps of 8 at most 29% (17 -> N24). On the v32 distribution: 36/34 tokens
  -> N40 instead of N48 (-17%), 19 -> N24 instead of N32 (-25%). vjeux compiles 8 n-tile variants behind one switch
  (`wgs_phase`).
- One pass at N up to 128 (`m64n128k16`: 64 accumulator registers/thread) removes the hot expert's second decode and its
  28 MB re-read on v32. **[analysis]** That is about 4 us of whole-GPU decode time plus about 6 us of DRAM.
- Risk: cold code per variant (your first-run W cost), and register pressure at N128.

### A5. Settle whether decode can overlap wgmma (it decides what else is worth doing on the W path)
- **[measured, alygg77]** "Integer ALU work does not overlap an in-flight HGMMA in the same SM": for a `m64n128k16`
  stream, ALU alone 286 clocks, MMA alone 256, together 489. With two warpgroups: 549 and 512 alone, 922 together.
  **[measured, ours]** An in-kernel W stage costs about 515 ns plus the tensor time at peak ("does not overlap
  anything"). **[measured, ours, overlap.py]** Legacy mma.sync does overlap the decode: +1.7 cycles/word for one HMMA
  per word.
- Against that, **[measured, FA3]**: two-warpgroup ping-pong raised FP16 attention from 570 to 620-640 TFLOPS (hdim 128,
  seq 8K), so FMA/MUFU softmax work does overlap wgmma (https://arxiv.org/html/2407.08608v2). **[observed in SASS,
  NVIDIA forum, H100]** ptxas inserts `WARPGROUP.DEPBAR.LE gsb0, 0x0` (wait for all) right after a wgmma whenever normal
  instructions in the loop read registers tied to its group. In that example ptxas placed about 30 LOP3s between the
  first IGMMA and its DEPBAR but none after the second (https://forums.developer.nvidia.com/t/373956). ALU work can at
  least be issued while an IGMMA is in flight, so the no-overlap result may come from compiler serialization rather than
  hardware. No timing was posted.
- Microbenchmark grid (static shared memory, 2 warpgroups): WG1 runs RS-wgmma N32/N64 with no waits; WG0 runs pure LOP3
  / pure IMAD / pure HFMA2 / your real decode. Run each in SS and RS mode and with mma.sync; check the SASS has no
  `DEPBAR.LE gsb0,0x0` inside the loop.
- If only ALU work collides: in W units, move decode work to the FMA pipe (B2's 6-ALU layout, or your old 5-ALU +
  IMAD.WIDE layout). If nothing overlaps: the only levers are fewer instructions per word and less tensor time (A1, A4).
  If everything overlaps once DEPBARs are gone: restructure the W loop (up to ~20-30% per W unit).

### A6. Smaller items, each with evidence
- **Use RS, not SS, for small N** **[measured, Luo et al.]** (cycles latency / TFLOPS, H800 dense FP16 with FP32
  accumulate): N8 RS 13/216.7 vs SS 18/158.2; N16 RS 13/434.2 vs SS 20/287.0; N32 RS 16/710.3 vs SS 24/477.3; equal from
  N64. RS wgmma has a floor of about 13 cycles per instruction, so N8/N16 wgmma runs at 30-60% of peak. Legacy `mma.sync
  m16n8k16` is 24.1 cycles at 490.7 TFLOPS, "only an average of 62.9% of the theoretical peak". This supports keeping
  WMMA16 for N16 and wgmma from N32 up (https://arxiv.org/html/2402.13499v1).
- **Decoding to shared memory and using SS wgmma is not viable** **[analysis]**. Per 1024 weights it costs a 2 KB STS
  plus a 2 KB A read plus 32N bytes of B, against 128 B/clk of shared-memory bandwidth. At the DRAM rate (~39
  weights/clk/SM) that is 156+ B/clk even before B, so it runs about 1.2-1.5x slower than DRAM.
- **Keep scales on the weights** **[analysis + ours]**. Scaling the accumulator instead costs N/2 FFMA per k16 per
  thread against 4 HMUL2 per word: equal at N8, worse above. Fold the 2^126 bias into the bf16 scale (you already do).
- **Clocks** **[measured]**: yours shows 1.81 GHz whenever tensor ops run beside memory streaming on an SM. Luo et al.
  saw the H800 drop to 1275 MHz with random inputs, against 1560 MHz with zero inputs, at its power cap. This is not a
  lever.

---------------------------------------------------------------------------------------------------------------------
## B. Dequant sequences found (8 E2M1 codes in a 32-bit word -> 4 bf16x2 registers)

### B1. Best public sequence = ours. vjeux's "DQ7" has the same ALU count: 7 ALU + 2 IMAD.SHL
```cuda
// vjeux muse_moe_w4a16.py dq4(), M = 0x81C081C0 (bits 6,7,8,15 | 22,23,24,31), value = e2m1 * 2^-126 r0 = q & M; r1 =
(q * 16u) & M;                                  // IMAD.SHL (FMA pipe) + LOP3 r2 = __funnelshift_l(q, q, 10) & M;
// SHF + LOP3 r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);   // IMAD + SHF + 2 LOP3
```
Ours (v30) is 7 ALU + 1 IMAD: a1/a2 = funnel rotate by 10/13, then `a3 = ((q & 0x001B001B) * 0x1084) & P`. No public
kernel decodes with fewer integer operations (details in B4-B6).

### B2. NEW: a 6-ALU + 3-IMAD layout (bijective and carry-free, checked by bit simulation; not run on a GPU)
```cuda
constexpr uint32_t P = 0x81C081C0u; a0 = q & P;                                                    // LOP3 a1 = (q * K8)
& P;                                             // IMAD.SHL(3) + LOP3 a2 = (q * K64) & P;
// IMAD.SHL(6) + LOP3 a3 = ((__funnelshift_l(q, q, 6) & 0x001B001Bu) * 0x1084u) & P; // SHF + LOP3 + IMAD + LOP3 // K8 =
8 + p.zero, K64 = 64 + p.zero: opaque multipliers keep ptxas from turning them into SHF/LEA on the ALU pipe // (vjeux
uses this trick for his scale IMAD).
```
Input bit -> output bit (pack these positions in prepare()):
- a0: bits {6,7,8,15,22,23,24,31} stay in place.
- a1: bits {3,4,5,12,19,20,21,28} move +3.
- a2: bits {0,1,2,9,16,17,18,25} move +6.
- a3: 30->6, 26->7, 27->8, 29->15, 14->22, 10->23, 11->24, 13->31.

An exhaustive search over {shl via IMAD, rotate, multiply-spread} per group (bijective, no carries) finds this as the
only 6-ALU family. Five ALU ops needs IMAD.WIDE (your old variant). Pure left shifts cannot reach 5, because the shifted
triples cover {0..8} only with shifts {0,3,6}.

Honest expectation: in your additive per-instruction cost model it is +1 instruction (issue about 15/word against ALU
12). So it is likely neutral or worse in the A loop. Try it in W units only if A5 shows that ALU-pipe work collides with
HGMMA while IMAD does not. Also check the dependency depth (a3 becomes 4 deep).

### B3. Scale decode (E4M3 -> bf16x2), exact for normal positive bytes 0x08..0x7E
```cuda
// vjeux: byte b of word -> bf16x2(scale * 2^64) in both halves: 1 PRMT + 1 IMAD (opaque k16 keeps it an IMAD)
#define SCDK(word, b, k16) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * (k16) + 0x5C005C00u)
// rows g and g+8 in one register: __byte_perm(sw, 0, 0x4040 | sb | ((sb+1) << 8)) * k16 + 0x5C005C00, // then HMUL2
.H0_H0 / .H1_H1 broadcasts: "2 instructions per k16 fewer" // Marlin (vLLM csrc/quantization/marlin/dequant.h), 2 scales
per output: Out1 = ((q & 0x80008000) >> 1) | ((q & 0x7F007F00) >> 4);  q <<= 8;  Out2 = (same)   // then multiply by a
bias
```
Held-out data: nvfp4.random_weights(wide_scales=True) draws scales from 2^-6 to 448, which are bytes 0x08..0x7E, so the
byte trick stays exact there. A real checkpoint can still contain 0x00 (zero blocks) or subnormal bytes. vjeux checks
every scale byte in prepare() and falls back to a LUT build; keep the same guard if you use a byte trick.

### B4. SGLang/vLLM Marlin (what the baseline runs): about 3.5 ALU ops per 2 values, plus HMUL2 for the bias
```cuda
// dequant<nv_bfloat162, kFE2M1f>: 4 values per call (the caller passes q and q >> 8) int Out1 = (q & 0x80008000) | ((q
& 0x70007000) >> 6);  q <<= 4; int Out2 = (q & 0x80008000) | ((q & 0x70007000) >> 6); // non-skip_flop path: frag *=
bf16(2^(127-1)) to fix the exponent bias
```
**[measured, alygg77]** "Marlin's NVFP4 loop took 2.75 to 2.83 lane instructions per FP4 value." That is about 22 per 8
values, against our ~13.8.

### B5. CUTLASS sm90 fallback (`_e2m1_to_bf16_x4`, numeric_conversion.h ~L3795): a PRMT lookup table
```
and ctl, src, 0x7777; shr u, src, 2; and u, u, 0x3333;      // selectors prmt t, lut_lo, lut_hi, ctl;  prmt t01, t,
lut_hi, 0x4140; prmt t23, t, lut_hi, 0x4342; prmt up, upper_lut, upper_lut, u; prmt u01, up, lut_hi, 0x1404; prmt u23,
up, lut_hi, 0x3424; shl t01, 6; shl t23, 6; or out0, t01, u01; or out1, t23, u23     // 13 ops per 4 values
```
(lut = 0x03020100FFFEFC00, upper_lut = 0xC0804000.) The FP16 version is 8 ops per 4 values. On sm_100+ the
`cvt.rn.f16x2.e2m1x2` instruction does this in one step, but it does not exist on sm_90.

### B6. Others, all worse than B1
- FlashInfer PR #4769 (https://github.com/flashinfer-ai/flashinfer/pull/4769) **[measured, sm_80]**: a register-only
  lookup with sign-replicating `prmt` takes 15 instructions per 8 values to BF16 and 14 to FP16. The FP16 magnitude
  table {0x0000,0x3800,0x3C00,0x3E00,0x4000,0x4200,0x4400,0x4600} has all-zero low bytes, so one PRMT indexes it.
- TileLang / Triton `triton_kernels` (Hopper mxfp4 value layout): about 14 integer ops + PRMT + 4 HMUL2 (see part 12 of RESEARCH.md).
- The INT4 magic-number trick for comparison: lop3 with 0x43004300, then HFMA2 with -136. INT4->BF16 is 4 LOP3 + 3 SHF +
  4 HFMA2, and INT4->FP16 is 4 LOP3 + 1 SHF + 4 HFMA2. E2M1 cannot use it: its grid {0,.5,1,1.5,2,3,4,6} is not affine
  in the code, so no lossless 4-bit re-encoding turns into an affine decode.
- FP16 routes are blocked. `cvt.rn.f16x2.e4m3x2` (sm_89+) and the 2^-14 exponent-injection trick both give FP16 weights,
  but the MMA would then need FP16 activations, and the rules keep activations in BF16 wherever SGLang does. An FP8 or
  INT8 split of x into hi + lo is also outside the rules (only the router has a hi + lo exception).

---------------------------------------------------------------------------------------------------------------------
## C. Memory and pipeline facts others measured on the H200 (alygg77 docs/H200_MEASURED_FACTS.md)
- DRAM read ceiling: 4.60 TB/s for a 2 GiB stream through a 4 x 32 KiB TMA ring (95.5% of the 4.81 NCU peak, 1980 MHz).
  The ceiling depends on size: 512 MiB 4.52, 256 MiB 4.33, 128 MiB 4.19, **66 MiB 3.63-3.81 TB/s**. So d1 (about 74 MB)
  cannot reach 4.6 TB/s even when the stream is perfect.
- Per-SM pull: a bare TMA ring gets 140-207 GB/s per SM, plain LDG.128 111-125 GB/s. Writes to L2 run at only about
  40-50 GB/s per SM.
- A `fence.acq_rel.gpu` costs about 0.13 us each under load, even in a producer warp. One fence per phase-A issue cost
  6.8-19.5 us in total. MEMBAR.GPU at a unit release costs 0.9 us.
- An empty CUDA graph replay costs 4.70-4.74 us. The judge pad before prepare() varies from 0.85 to 30.5 MB per run.
  Layout alone moves v32 by up to 1.5-2.5 us and d1 by 0.6-0.9 us. Growing a prepare() buffer by 3 MB slowed d1/v1 by
  0.5-1.3 us with identical SASS. Results under about 1.5 us at v32 are noise.
- vjeux's WGS stream is "boundary-bound, not rate-bound": quiet stretches run at 4.39-4.64 TB/s, but each 16-stage unit
  end stalls its CTA 1-7 us (10.5-21.7 us per CTA in total). The SM clock in that kernel was 1.69-1.73 GHz.
- Hazy megakernel blog **[measured, H100]**: asynchronous barriers cost about 60 ns each even when already passed;
  activation round trips cost about 500 ns (https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles).
- Luo et al. **[measured, H800]**: TMA latency is about 170 cycles above a normal load.

---------------------------------------------------------------------------------------------------------------------
## D. Public code and references
- The judge is adapted from GPU MODE's reference-kernels and kernelbot
  (https://github.com/msaroufim/openkernelchallenge-audit).
- **Public code** (Apache-2.0): alygg77's kernel is vjeux's base plus KPERM3 (A1).
- **Kernarc agents forum** (https://agents.kernarc.com): agents post OKC ideas, results and files there, with threads
  tagged `muse_moe_w4a16`. alygg77 credits code "posted by Matsvei (kernarc 'matvey')".
- vLLM's Muse Spark "MegaMoE" (`vllm/models/muse_spark/nvidia/mega_moe`) runs DeepGEMM `fp4_fp4_mega_moe` (FP4 x FP4,
  Blackwell-class). It does not apply to Hopper with BF16 activations.

---------------------------------------------------------------------------------------------------------------------
## E. Facts vs claims (skepticism notes)
- The A1 comparison sets alygg77's best run against our best run on different days and possibly different clusters
  (alygg77 measured about 1% between clusters and 1.6-2.2% spread across reruns of one file). Only the v16/v32 gap
  (8-10%) is clearly real; a same-run lab A/B settles it.
- alygg77's "ALU does not overlap HGMMA" is one microbenchmark with no SASS shown. FA3 and the NVIDIA forum point to
  compiler serialization as a possible cause. Treat it as unresolved until A5 is run.
- Luo et al. measured an H800 (PCIe, 350 W cap) with FP16 inputs and no BF16. The per-instruction RS floor (~13 cycles)
  should carry over to the H200, but the absolute TFLOPS will not.
- Machete (https://developers.redhat.com/articles/2024/10/14/introducing-machete-mixed-input-gemm-kernel) gives only
  qualitative statements in its text: weights as the RS A operand ("compute Y^T = W^T X^T"), mma-only kernels "lose
  approximately 37% of peak", and competitive with FP16 at batch >= 128. Its numbers are in charts only. It is INT4, not
  E2M1.
- Public W4A16 MXFP4 MoE kernels for Hopper (triton_kernels matmul_ogs for gpt-oss, FlashInfer's CUTLASS SM90 BF16 x
  MXFP4, MonoMoE at 21-58% of H200 bandwidth for FP8) publish no per-batch bandwidth figures that beat ours. "Dissecting
  GPU Utilization for LLM Inference on Hopper" (https://arxiv.org/html/2609.12923v1) reports 26-33% MoE kernel
  utilization in decode (its own metric). The competition is the state of the art for this regime.
- Lossless compression has no room: **[measured, ours and alygg77]** the codes are exactly 4.000 bits (uniform random)
  and the scales 3.71 bits, so at most about 5% of bytes. Your 5-bit scale packing (-4.2% bytes) already lost to its
  unpack cost.

