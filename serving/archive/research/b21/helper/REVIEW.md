# Review: wide W unit (nvfp4_experts.cuh, wt-next vs snap-K)

Scope: timing-dependent hazards and rare geometry only. Read-only; no build or GPU run.
"Read" = checked line by line in the code. "Inferred" = depends on toolchain or hardware behaviour that I did not verify.

## Verdict
I found no confirmed race or bounds bug. The wide path adds no new synchronization edges. It reuses the
run_w handshakes (the full/empty ring, the four pempty waits, bar 1 x2, bar 2 + w13_ack, the CNT1/CNT2 atomics),
and every geometry quantity it changes stays inside its region. Each finding is listed below, most relevant first.

## 1. Races / ordering
- Ring parity (read): the stage counter n advances by 1 per A unit and by wstages(nv)=32 per W unit, wide or
  normal, in the producer (1131), the loader (1208), the consumer (1910) and run_wide (1751). Slot parity is
  (n/NSLOT)&1 everywhere. Full barrier count 2: a W stage gets producer expect_tx(wmt*GRAN) plus loader
  expect_tx(nv*256); an A stage gets expect_tx plus a plain arrival. Mixing wide, normal and A stages cannot skew
  the phases.
- Slot contents (read): wide = weights [0,9216) then tokens [9216, 9216+NV*256) <= 41984 = SLOT. Normal 64 ends at
  34816; an A unit ends at 36864. Producer and loader both write only after the empty wait (1135, then descb 1140/1210).
  Consumers release only after wg_wait<0> (1782-1783).
- Staging tile T versus the reducer (read): run_wide 1788-1792 waits pempty for posts na-1..na-4 with parity
  (k/NPART)&1. ABA is impossible: the reducer cannot complete post k+4 >= na before this warp posts na (pfull
  count NCW). The reducer arrives pempty only after its partial reads (1970-1971), or after bar.sync 2 for markers.
  The second bar.sync 1 (1803) keeps the next post's partials from overwriting T before every warp has copied
  it out.
- Benign, pre-existing: the reducer dry passes n=-2,-1 (1936-1972) read buffers 2/3 with no barrier. If a CTA's
  first item is W13 (every CTA in an all-wide launch) they can race T writes. In practice the 32 stages come
  first. The values only feed scratch-row stores, so there is no correctness effect, but racecheck would flag it.
- Counts (read): wide W13 unit -> +8 to CNT1. Units per pass 512/8=64, so the target NMT1*nche = 512*P (1251,
  1325) matches. The gating is per expert over all passes, which is conservative.
- Named barriers (read): bar 1 is used only by the 8 consumer warps (2334, 1797/1803, 1718/1724, 2000/2046). All warps
  see the same descriptor sequence, so the counts match. bar 2 = 8 arrive + reducer sync, serialized by w13_ack.
  bar 3 is guarded by the same S.nwe>0 on both sides. bar 5 = warps 1-7.
- wgmma (read plus inferred): there is a fence before each group, so the A regs and acc init are covered. The
  wait<1> pipelining is the same pattern as run_w GS=2. Reusing A regs while a group is in flight depends on
  ptxas liveness (inferred). Check the ptxas output for C7510/C7515 "wgmma serialized" warnings on run_wide<N>.

## 2. Bounds
- T: max byte = 3*(NV/8)*256 + (NV/8-1)*256 + 128 + 7*16 + 14 + 2 = NV*128 = 16384 at NV=128. That equals
  NPART*NCW*32*16 exactly (static_assert 251), and every byte is written once (injective feature to slot map).
- Copy-out: [h*NV*128, (h+1)*NV*128) with h = d.mt/8 < 64, so it ends <= NV*8192 = the pass size. 16 B aligned.
- B descriptor: (addr>>4) + 7*(NV/8)*256/16 = 8448 + 1792 < 16384, so there is no carry into the LBO bits.
- TMA: box 144x1x8 = 9216 B = expect_tx. d.mt % 8 == 0, so rows stay in range. SLOT = 328*128, so destinations
  are 128 B aligned.
- Packed tiles: rows used = sum P*nv <= pairs + 16*sum P - nwe. sum P <= 8192/128 + 32 = 96, so padding is
  <= 1536 rows, far below TILE_PAD_ROWS=10240. The comment "64 * 160 / 160 passes" is stale but safe. Byte
  offsets stay below 80 MB (int is fine).
- SMEM (computed for MAXM_N=1024): ring 167936, part 16384, bars 192, descs 128, Sched 47216 at 184640, total
  231856, limit 232448. Only 592 B of headroom: a compile-time trap for future Sched growth.

## 3. Rare cases
- Pass rule (read): every expert with >= 65 routes is wide in all its passes. For P>=2, ceil(ne/P) >= 128-127/P
  > 64. Normal experts are always P=1, so the run_w multi-pass path is now dead.
- 65 routes: P=1, nv=80, 15 padding columns. The padding xp columns are stale (never packed), but wgmma columns
  are independent and epilogue_wc sends col >= ncols to row MAXPAIRS. 129 routes: passes of 64 and 65, nv=80.
- All wide (no A units): D=0, cta_range gives a0=a1=0, no dynamic pool. Fine apart from the benign dry-pass race.
- Zero local routes: nwe=0, nW=0. Unchanged path.
- A_PATH_ONLY / MPASS: SLOT=STAGE, so the layout is identical. run_wide and the wide epilogues are not instantiated.
  wgmma_n80..128 are unreferenced internal functions. Two small effects remain: the kernel takes 4 maps (param
  +256 B), and the host encodes 4 maps per launch in every build (two extra cuTensorMapEncodeTiled per eager
  call). The new static_assert (251) also binds A-only builds: NPART_N<4 would no longer compile.
- -DWC80 alone would leave WC96..WC128 undefined (compile error only).
