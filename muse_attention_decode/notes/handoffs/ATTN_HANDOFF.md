# Attention → decode-layer handoff (Nov 5)

Short answer: **the layer already runs our best attention kernel wherever ours beats the alternative in-layer.** The
remaining standalone wins are each **≤ ~0.03 % of the layer score**, by layer leverage per µs: d1s 0.19, v1s 0.126, d16s 0.087,
d32s 0.069, d1f 0.066, v16s 0.049, v1f 0.044, v32s 0.036, d16f 0.030, d32f 0.024, v16f 0.017, v32f 0.013 (% / µs).

Base checked: `sub_final62a.py` (996,698 B).

## Per shape: what the layer runs vs our best standalone (H200-verified) kernel

| shape | layer (final62a) | our standalone best | in-layer evidence | est. layer gain |
|---|---|---|---|---|
| d1s | generic attn_kernel K1 C16 (ntiles ≤ 2 path, both tiles in parallel) | lean1s | lean1s PDL port measured in-layer: **slower** (d1s +1.3..+3 µs, local, 2 rounds) | none, keep |
| d1f | A7 | attn_kernel D1F 14x16 | your Oct 31 H200 profiles: A7 0.6 µs faster in-layer | none, keep |
| d16s | FXS (our FX, C 8, FB 2, carveout) | same | — | already ours |
| d32s | A7 | our FX C7 3-stage | your measurement: A7 ~1.3 µs faster in-layer | none, keep |
| d16f / d32f | our HS attn_kernel (HSU16 8 / HSU 12) | + HS_DT (FB 2) | local in-layer neutral (+0.15 / +0.25 µs); an H200 A/B decides (ab354: ~+0.015%, adopted) | ≤ +0.08 % if the H200 matches standalone, else 0 |
| v1s | lean8s VAR 3 | lean8s VAR 67 | VAR 67's bulk page-table prefetch runs pre-wait in-layer, so no difference expected | ~0 |
| v1f | attn8g3 V1F (K 15, C 4) | + G3_DEEP (6/8-tile prologue) | standalone −0.35..−0.45 µs; needs kernel code you don't have | ~+0.02 % (not worth the port now) |
| v16s | attn8g3 (G3_BATCHES has 16) | attn8ys | standalone −0.12..−0.24 µs; needs a ~25 KB port | ~+0.01 % (skip) |
| **v32s** | **attn8g (old kernel)**: `G3_BATCHES = (1, 16)` | attn8g3 (G3_BATCHES (1, 16, 32)) | standalone H200 −0.6..−0.8 µs (2 A/Bs, Oct 31) | **~+0.025 %, one-line change** |
| v16f / v32f | attn8q<104> | attn8q / attn8bq + SPEC softmax + BALQ | standalone v16f −1.6, v32f −0.8 µs (SPEC); needs kernel code | ~+0.04 % (not worth the port now) |

## Drop-in steps (each knob-free or default-off)

1. **v32s on attn8g3** (cheapest): in `sub_final62a.py` change `G3_BATCHES = (1, 16)` → `G3_BATCHES = (1, 16, 32)`
   (+4 bytes). The dispatch already sets the G3 bit (2097152) for `window and B in G3_BATCHES`, and attn8g3 has the C == 2 /
   C == 3 / generic sliding instances. Run your v32-load nearby subset for correctness (B 32 L 8 sliding plus a neighbour
   such as B 33), then one H200 in-layer A/B column. Expected: v32s −0.6..−0.8 µs if it transfers, ~+0.025 % layer.
2. **HS_DT** (already delivered): `python3 /home/ubuntu/okc-work/muse_attention_decode/scratch/layerl1s/mk_hsdt_layer.py <base> <out>`.
   Default off (`MUSE_A_HSDT=1` enables it); size-neutral (it deletes the production-dead ONEH / D1F / FXS-C7 dispatch paths).
   Verified on the f60e base with nearby.py: "check ok" on d16f / d32f / d8f / d16s / d1s, both knob settings, 2 rounds. Your 13
   tests have not been run on it. Local in-layer neutral, so only your H200 A/B (ab354) decides.

## Integrity note

The embedded A7 kernel (public alygg77 / vjeux code) has a **SPEC mode** (`MODE & 8`, kernels `ksp` / `ksp1`). It *guesses the
sequence length as `max_pages - L`*, starts gathering, verifies against `seq_lens`, and redoes the work if the guess was wrong.
Results are always correct, but the speedup only exists because the benchmark sizes the page table to the length. We
rejected exactly this in the attention entry as possible **workload gaming** ("submissions that game the judge or workload"
can be removed in the final review). The A7 launcher picks it for `B == 1 && P == 1 && !cl && !unev && grid.y == 1`. Your d1f plan
`(1, 1, False, 1): nc=8, coop=1, n_splits=252` most likely avoids it (clusters, and n_splits in (nsm, 2 nsm] → UNEV). If any
layer path does reach it, its gain is ≤ ~0.5 µs (≈ 0.03 % at d1f), which is not worth a disqualification risk; forcing the
non-SPEC kernel there is the safe choice.

## Dead in-layer (don't repeat)

- lean1s PDL port for d1s: slower in-layer (`scratch/layerl1s/mk_l1s_layer.py`, results in `scratch/layerl1s/l1s_ab1.txt`).
- d1s 8-warp split: ≤ −0.2 µs net after the in-CTA pair combine (≈ +0.04 %) for an invasive change; not built.
- STG / STG2 batched staging: the layer's ab341 found them within noise on the H200.

## What happened afterwards (Nov 5, measured)
- d1f A7 plan `(1, 1, False, 1): nc=8, coop=0, n_splits=252` (was coop=1): local -0.5..-0.95 us at 20K-120K; H200 -0.8..-1.1 us
  (layer ab377) -> adopted in the layer's final62d.
- v32s on attn8g3 (`G3_BATCHES += 32`): local in-layer A/B inside the ~2 us run-to-run noise -> not adopted.
- A7 carveout at d32s (`MUSE_A7C32`), pre-wait K/V at d1f (`MUSE_A7PKD1F`): dead locally and on the H200 (layer ab378).
- SLIDE_ST3 for d1s, HSU16 12/16 (d16f), HSU 8/16 (d32f), HS split 8x1 (d32f), attn8q one-wave / 512-CTA splits: all neutral or
  worse in-layer.
- v16s forced attn8g3 C=2: -6.3 us at 80K locally but +1.5..+2.2 us at 20K / 120K (a ctx-specific layout effect) and worse on the
  H200 even at 80K (layer ab383) -> rejected.
- The layer removed A7's SPEC mode (MODE & 8) from its final code (final62c onwards).
