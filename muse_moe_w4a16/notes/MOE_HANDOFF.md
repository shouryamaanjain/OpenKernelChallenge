# MoE handoff for muse_decode_layer

Written Nov 5 for the muse_decode_layer work, which embeds copies of this problem's MoE kernels.

## Bottom line

The decode layer already runs, or is now H200-testing, every MoE improvement of ours that applies to it. The one new
item is the A-path port, which is in your probe as ab368.

## 1. Ported: PACKSC + MPL2 in the T 2-16 MoE (muse_layer_v287_moe)

- **Files**
  - Patch tool: `muse_moe_w4a16/tools/patch_layer_moenew.py`, applied to `muse_decode_layer/sub_final62a.py`.
  - Result: `muse_moe_w4a16/scratch/layer_moenew.py`.
- **What changes**, all under `#ifdef MOENEW` in `MOE_SRC`:
  - `stage_mma` (the A-unit decode loop): rows g / g+8's scales go into one bf16x2 (`scale2p` = PRMT + IMAD), and
    `dequant_p` multiplies by a broadcast half. That's 16 fewer instructions per A loop, with the same products as
    `scale2` x2 + `mul.rn.bf16x2`.
  - MPASS builds only (bucket 16): the A unit's weight TMA uses evict_normal when the expert has several 8-column passes
    (`S.nche[d.e] > 1`), so the second pass hits L2.
- **Knob**: `_moe_flags` adds `-DMOENEW` for `_MOEX` bit 128 on DBG_NOW builds. Use `MUSE_MOEX=144` (production 16), and
  set `_MOEX_PRE = [16 | 128]` to prebuild. Without the bit every build is byte-identical to sub_final62a.
- **Expected saving** (MoE problem measurements):
  - PACKSC: ~0.2-0.5% of A-path time at T=8 and T=16.
  - MPL2: ~1% at T=16 (local judge bs16 -0.94%; it only helps when an expert has >8 tokens).
  - Roughly 0.2-0.4 us at T=8 and 0.5-1 us at T=16 per call. The H200 A/B decides.
- **Verified**
  - MoE-only bitwise check (`muse_moe_w4a16/scratch/layer_moenew_moeonly.py`): both builds back to back on the same
    inputs per A-path call, 16/16 equal, max |diff| 0. Covers verify 1 + decode 16, sliding + full, 4 seeds.
  - Harness 13/13 with MUSE_MOEX=144.
  - Note: whole-layer outputs are not bitwise-stable even production vs production (7/8 differ in a control), so only
    MoE-level comparisons are meaningful.
- **Status**: H200 A/B ab368 (v1 + d16, two copies): PACKSC adopted for the T <= 8 build (b8); MOENEW at b16 lost
  (+1.5 us at d16 sliding) and stays off.

## 2. Checked and not applicable / not worth it before 06:30

| Item | Why not |
|---|---|
| FWARM (dry-run of the W kernel's final pass at the grid barrier; ~1% on W shapes for us) | In the layer the WGS kernel returns after phase B (`if (p.lfin) return;`), and your separate finisher does the combine, so the in-kernel final pass never runs. |
| W32 build (bs <= 32: 32-row x slots + 4th weight slot; -0.5% d32 on H200) | `tools/patch_w32.py` does not apply to your fork's source (anchor `WGS_NS = 3` absent). It would need a manual port + T <= 32 dispatch for ~+0.08% geomean. |
| DQ1A / phase-1 1-unit pool | Already in production (`_MOEDQ1 = 2`, `_MOEDQ1PC = 1` OR'd into the calls). |
| NOCNT / EARLYARR | Re-tested neutral in-layer (ab347). |
| IDXORD, STAG2 | Need the FASTD1 start-up machinery your fork lacks. |
| NMTSH | Measured 0% in-layer (alab5). |
| D1K (our bs-1 kernel, now with D1_PEK=4) instead of moe8 at T=1 | Your earlier port was neutral in-layer; moe8 fuses routing + pre-expert norm, which D1K would have to absorb. |
| PEK-style wait thinning in moe8 | moe8's partial-buffer wait is already once per unit and never fires at d1. |

