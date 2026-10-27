# moe8 overhead work (Oct 27, worker fork) - H100, moe8 + moe8c graph replay, L2 flushed; dev/moe8_time.py
- Change: reducer warp (W_RED = NCW + 1) replaces the per-unit [A] barrier + 16-warp reduce/SwiGLU/swap; ring "empty" arrive moved after the dependent stores (fixes a latent slot-reuse race: without [A], d32-max failed 27/30 launches, 8 warps 20/20); EARLYBQ (T = 1 B rows right after the PDL wait) is now opt-in (-DM8_EARLYBQ: it hurt, see below). Backup of the old source: dev/moe8_src_pre_ovh.py.
- NOLOAD, 16 w x 3 slots (layer flags), old -> new: d1e2 24.45 -> 23.63 (-3.3%), d1e3 31.46 -> 29.97 (-4.7%), v1e7 57.70 -> 53.63 (-7.1%); 8 warps 28.64/37.09/63.94 -> 27.52/35.71/60.90.
- Real load, 16 w: d1e2 34.48 -> 33.44 (-3.0%), d1e3 43.34 -> 42.56 (-1.8%), v1e7 82.67 -> 81.09 (-1.9%); 8 w 40.43/49.26/91.25 -> 39.74/47.68/89.42. No regression anywhere.
- Opt-in flags vs the new default (NOLOAD / real, d1e2 d1e3 v1e7): -DM8_PROG -DM8_BULKRED -1.2/-1.9/-1.2% / -2.1/-0.8/+1.1% (marginal); PROG alone ~0; EARLYBQ off ~0 standalone; HOIST +1.3% (16 w: the cap is 96 regs, 5 warps on two SMSPs); NSLOT 4 + NPK 1 +0.4..+1% / up to +4.4% (worse); NT1 spills. NORED (no W2 epilogue) -2..-4%, NORED2 (staging, no red) slower: the reds are cheap, the staging is the cost.
- Correctness: dev/moe8_rep.py (10-30 launches per case, all 8 moe8_test cases incl. chunked d16/d32) clean for the default (8 and 16 warps), BULKRED, PROG+BULKRED+HOIST, NSLOT4/NPK1 variants; errors 1.62-1.68e-3 vs fp64. Final source also clean with DYN=25 and moeh_test AMAX=8. Not run: the layer TL A/B (dev/tl/tl_m8A.py vs a rebuilt tl_m8B.py, dev/tr_out/tl_ab.sh).
- Safe: the default build (no new flags). PROG / BULKRED are correct but only worth ~1-2% compute-bound; leave off unless an H200 A/B says otherwise. Do not use HOIST / NSLOT 4 / NT1.

## Fixed per-call cost (d1e2, 16 w x 3 slots, H100; dev/moe8_ph.py, globaltimer per CTA, 0.256 us ticks; median over CTAs, us after the first moe8 CTA entry; NOLOAD | real)
- after PDL wait 0.51 | 0.51; tables ready 1.54 | 1.54; cluster arrive done 1.79 (was 2.30 with the release arrive); consumers past bar 6 2.05; producer first TMA 3.07 | 3.07; first stage data 3.33 | 5.63 (max 7.94: the start-up ring fill, 132 x 108 KB, saturates DRAM).
- W13(0) end 6.91 | 10.75; W13(1) end 10.75 | 16.64; W2(0) 11.01-13.06 | 16.90-21.50; W2(1) 13.57-15.62 | 21.76-24.06; exit (cluster_sync) med 16.38 max 16.64 | 24.58 / 25.60; moe8c after its PDL wait 17.15 | 26.11; moe8c end 19.97 | 28.93. Graph event 23.30 us NOLOAD -> ~3.3 us of launch / event outside the kernels.
- So the "fixed" ~11 us at d1 = launch ~3.3 (not ours) + start-up to the first stage ~3.3 (2.8 after the PDL wait: tables 1.0, handoffs 0.5, producer's first issue ~0.8 unexplained) + exit / PDL handoff ~1.3 + combine 2.8 + the last W2s after the last W13.
- Fixed now (default): relaxed cluster arrive when no dynamic tail (-0.5 us), EARLYBQ now opt-in (it delayed bar 6 by ~0.5 us: the release arrive waited for its loads), combine with ids / weights / gs2 in one round trip (3.3-3.6 -> 2.8 us). Loading all 8 z rows unconditionally was slower (5.4 us: 4x the bytes on one SM).
- Totals pre_ovh -> new: NOLOAD d1e2 24.67 -> 23.30 (-5.6%), d1e3 31.36 -> 29.74 (-5.2%), v1e7 58.08 -> 53.87 (-7.2%); real 34.22 -> 32.75 (-4.3%), 43.54 -> 42.54 (-2.3%), 83.10 -> 81.14 (-2.4%). Correct: moe8_rep all cases, DYN=25, moeh_test AMAX=8.

## Producer-first start (M8_PFIRST, default; -DM8_NOPFIRST = old start, -DM8_PF1 = only at T = 1)
- The producer warp initializes the barriers, fills the unit list, builds the routing tables (T <= 32, not fused / hybrid; those keep warp 0) right after the PDL wait and issues unit 0's first NSLOT W13 stages (fresh slots, no empty wait; capped by p.cap) before the block sync / cluster arrive; bar 6 is skipped; at T = 1 the consumers load the token row right after the PDL wait (before the stages). Each CTA builds identical tables, so a cluster stays consistent; unit 0 is always static (dynamic claims start at ns), and the producer's main loop starts at n = npf.
- Phase stamps d1e2 (dev/moe8_ph.py, us after the first CTA entry): first weight load issued 3.07 -> 1.79 NOLOAD, 3.07 -> 2.05 real; first stage data 3.07 -> 2.56 NOLOAD, 5.38 -> 4.35 real (slowest CTA 8.19 -> 6.40); moe8 exit max 16.64 -> 15.87 NOLOAD, 25.60 -> 25.34 real.
- Totals NOPFIRST -> PFIRST (two runs, 5 / 8 rounds): NOLOAD d1e2 23.22 / 24.45 -> 22.59 / 22.24, d1e3 29.70 / 30.11 -> 28.96 / 28.58, v1e7 53.63 / 53.86 -> 53.28 / 53.38, v1e5 36.00 -> 35.39; real d1e2 33.62 / 32.96 -> 33.18 / 32.80, d1e3 42.75 / 42.80 -> 43.10 / 42.42, v1e7 81.22 / 81.98 -> 81.65 / 82.72, v1e5 53.14 -> 53.81. Real-mode differences are inside the H100 noise (identical T = 8 code in two builds differed by up to 2%): needs an H200 A/B.
- Correct: moe8_rep all 8 cases (16 w 8 launches, DYN=25, 8 w), moeh_test AMAX=8.
- Proposal 2 (the ~0.8 us before the old first issue) is a trace artifact: the -DM8_TRACE build of the old start spills (8 B) and reloads a local right after bar 6 (an L2 miss after the flush); the production build has no spill.

## PFIRST off (H200 ab36: layer d1 -1.1%, v1 -1.3%); tail (M8_TAIL, default on; -DM8_NOTAIL old, -DM8_NOHALF exit part only)
- TAIL = (1) relaxed final cluster barrier (cluster_exit; every remote access into a CTA was waited on / returned before
  its issuer arrives; the release waited for the last W2 reductions: loop end -> exit 0.77 -> 0.26 us at d1e2) and
  (2) half-stage full barriers (stage_load: two 18 KB loads per stage, warps 0..NCW/2-1 wait only for the first half,
  which holds exactly their W13 granules / W2 records): half the warps start a stage early and the final drain halves.
  The end-of-kernel Dg is re-derived from the tables (keeping it live spilled 8 B with HALF). 96 regs, no spills.
- Phase stamps d1e2 (old start), NOTAIL -> TAIL: NOLOAD exit 15.87 -> 15.62 (max 16.13 -> 15.87), combine after its
  wait 16.64 -> 16.38, end 19.46 -> 19.20; real first data 5.63 -> 5.38, combine after wait 26.11 -> 25.60, end
  28.93 -> 28.67.
- Totals (8 rounds) NOTAIL | TAIL | NOHALF | TAIL + moe8c_slices(8): NOLOAD d1e2 23.42 | 22.94 | 22.82 | 22.34,
  d1e3 29.76 | 29.28 | 29.06 | 28.16, v1e7 53.63 | 53.57 | 53.25 | 54.08, v1e5 36.16 | 35.62 | 35.39 | 36.16;
  real d1e2 33.52 | 32.32 | 33.25 | 31.33, d1e3 43.46 | 42.05 | 42.66 | 41.01, v1e7 81.34 | 80.62 | 80.99 | 80.96,
  v1e5 53.54 | 52.42 | 52.54 | 52.94. HALF is the real-mode part (d1e2 real -2.8% over NOHALF), the exit the NOLOAD.
- Sliced combine (moe8c2, now with the same one-round-trip prologue) helps at T = 1 (real d1e2 -3.1%, d1e3 -2.5% on
  top of TAIL) and loses slightly at T = 8 (+0.4 / +1.0%): call moe8c_slices(8) before T = 1 launches only.
  moe8c_slices(int64) is declared in MOE8_CPP (add "moe8c_slices" to the load_inline functions list).
- Correct (old start + TAIL): moe8_rep all 8 cases (16 w, SLICES=8, DYN=25, 8 w), moeh_test AMAX=8.
- Not done (analysis): finer units do not help at d1 (128 units / 66 clusters is already at the 12-stages-per-CTA
  balance limit; the NOLOAD tail is real work); using the idle producer + reducer warps for the last W2 would save
  ~0.2 us at d1 (16 -> 18 warps on one W2 phase) at a high complexity cost.
