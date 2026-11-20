# Nov 5 2026 night (01:30-03:15 UTC): decode-layer d1 work with muse-decode-layer-32

## Delivered
- **UZP** (`dl_uzp_patch.py`, knob MUSE_UZP): the T = 1 z-mode unpooler's 8 consumer warps build their own bf16 B tiles
  after the PDL wait (warp 8 did all units serially). Neutral on the H100, **H200 -0.3..-0.4 us at d1 s and f in 3 of 3
  probes (ab361-363)** -> in final62a (scored 2.3124 on a slow node).
- **H200 moe8 stamp probe** (`mk_m8probe.py` -> `sub_m8p.py`, check 393b1883): PDL release == last moe8 entry; wait -> first
  weight TMA 2.65 us (logits 0.63 / sort 1.33 / tables 2.15); data0 +1.66 us; W13 0.99 us/stage; tail (unpooler + bnd4z)
  6.4 us after the last moe8 exit; tracing overhead +6 us total (phase deltas valid).
- **final62a validation** (`scratch/val62`): cold prepare 208 s local, nearby 74/74 (median 1.0013 vs final60g, no cliffs),
  held-out seeds 121-132 96/96.
- **ZS** (`dl_m8zd_patch.py` + `dl_m8zs_patch.py`, knobs MUSE_M8ZD / MUSE_M8ZS): same-expert unit pairs merge their W2
  z partials in idle zst before red.add (per-address RMW depth 32 -> 16 at d1). Correct (check_shapes, 13/13), neutral
  locally; sent for an H200 probe (end-of-grid red-drain hypothesis). `sub_zs62a.py` = final62a + ZD + ZS (defaults 0).

## Measured and dead
- ZD (direct scalar reds from the mma accumulators): H200 neutral (ab363). UC (unit list cached in registers): no change
  to the ~0.5 us unit boundaries. VB (reducer issues first TMAs): race + slower. Logits-before-p-TMA: neutral (H200 M8LF).
- moe8 unit boundaries (~0.45-0.7 us x 3 per CTA at d1): not getu/LDS, not fences (SASS: none in the path), not spills
  (96 regs / 0 local), not stamps; likely front-end (instruction/constant fetch at the W13 <-> W2 code switch; first stage
  after a boundary is slower). ncu blocked: ERR_NVGPUCTRPERM.
- T > 32 projections: smem bytes/MAC = 4/C + 2/R + 1/32 -> only 128x256 tiles reach tensor rate; bigger tiles need 7-way
  split-K (SM->L2 ~20 GB/s/SM). cuBLAS / dg / og already at the practical bound.

## Tools
- `m8stage_local.py`: per-stage clock64 timeline of moe8 (warp 0 of every CTA, smem stamps), `-DM8_L2SRC=16777216`
  reproduces the H200's consumer-bound regime on the H100; `M8V=<variant.py>` applies a source patch.
- `tail_local.py`: unpooler + bnd4z stamps on the moe8 globaltimer clock.
- `ab_*.py`: in-process paired A/B of module-global knobs (one shared pool per shape, flush between replays).
- `../val62/validate.sh FILE TAG`: renamed-module cold copy -> 74 nearby shapes -> 12 held-out seeds.

## 04:30-05:35 UTC (helper for muse-decode-layer-32, base sub_final62c.py)
- final62c validated (val62/v62d: prepare 212 s, 74/74 nearby, 96/96 seeds, median 0.9989 vs final62b).
- Judge-like nsys timeline: tl62/tl.py (NVTX per case) + parse.py (kernels grouped by cudaGraphLaunch correlationId).
- qkv T<=8 (rd, 144 CTAs x 16 warps on 132 SMs): per-CTA stamps (tl62/qk*.py, RD_TL + %smid): no tail on the H100;
  an unfoldable ALU-stress proxy makes the 12 doubled SMs the tail. QCL (qcl/dl_qcl_patch.py: CS4/WK4 cluster split-K
  on the q16 packing, bitwise exact) -> H200 ab374 DEAD (+0.4..+0.7). CS8/WK2 +3-4 us locally (dead).
- v1 s o-proj: lean8s holds 64 SMs (87 KB) -> o-proj CTAs 68..131 enter at the release (ovt/ogt.py stamps).
  lean8s trigger-at-entry +1.8 us (dead); 6-stage co-resident o-proj worse; OTIER (otier/dl_otier_patch.py: first
  68 CTAs x 10 units, rest split) o-proj end -0.7, layer -0.2..-0.3 local.
- T 9-32 o-proj (ofkr): OFKP (ofkp/dl_ofkp_patch.py: wg_wait<1> pipelining, bitwise exact) d32 s -0.8..-1.2 local.
  d16 s: ofkr CTAs enter at the release because the FXS attention runs at carveout 58% (132 KB) to co-reside with the
  58% qkv; CV16 100 makes ofkr co-reside (stored +3.1 vs +5.6) but the layer is +2.9..+3.3 us slower; attention-only
  100% +2.0..+2.6 -> dead.
- Stack for the probe: stack/sub_pt62c.py (final62c + OFKP + OTIER, 999,495 B, both knobs default 0, 13/13).
