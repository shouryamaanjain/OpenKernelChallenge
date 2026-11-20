# H200 lab results (Oct 31 - Nov 2)

These are the technical results from the H200 lab plans of Oct 31, Nov 1 and Nov 2; the plans themselves are left
out. Every number is from the judge's H200 unless marked local (H100) or grid 80 (the H100 run with 80 CTAs, our H200
emulation). RESEARCH.md has the full context for each item.

## Per-shape budgets (where the time went, v180f-era code)

- **d1:** ~8.6 us of fixed cost: the ideal start is missing ~1.9 us, the handoff costs ~1.7, and the tail ~1.9. That
  is ~5% of the geomean at most.
- **A shapes (J16 / J32):** ~17-18% over the byte floor, made of start ~4 us, units 6-10% over DRAM, expert switches
  ~3 and end ~3.4. That is ~3% of the geomean.
- **W shapes:** start ~10 us and end ~17 us (B-end spread 9, barrier 2, final pass 5-8.7), with ~15 us of unit
  boundaries on the critical path: ~4-5% of the geomean.
- **Excess over the DRAM floor (judge-effective, Nov 2):** d1 +8.3, d16 +18.3, d32 +25.1, v1 +8.8, v16 +32.1,
  v32 +57.2 us.
- **H200 per-unit A item times rise with expert count:** phase-0 medians d1 1.02, J8 1.06, J16 1.12, J32 1.11 us.
- **The A shapes are consumer-bound on the H200 (lab110/128):**
  - An item takes 1.12 us (mma 0.97 + B 0.07 + post 0.09 + dw 0.04), against 1.04 us of DRAM per 36 KB unit.
  - The clock is 1.78-1.81 GHz under tensor plus memory load.
  - The A loop runs at ~27 cycles per warp-word (2 consumer warps per SMSP, IPC ~0.51), against an ALU-pipe floor of
    ~15 (7.6 ALU ops x 2 cycles).

## Confirmed on the H200

- **Dead:**
  - CSC everywhere (lossless 4-bit scale compression).
  - WGS cost-table refits (+3..+6%).
  - FIN2 / FINC (+1.1 / +1.3%).
  - XFAST / GATHV (crash).
  - EARLY2 off, DEPTHF3, DQ variants (+-1%), touches off (+6%).
  - CWARM (dry combine).
  - XNOREL: the ceiling at the kernel end is ~0.
- **Small wins:**
  - STAG2=300: d1 -1.3%, d1x4 -1%.
  - The a32 build on d1: -1%.
  - DQ_PER_CTA=4 on b8: d1 -0.5%, unconfirmed.
- **Nov 1 evening:**
  - D1K adopted for bs 1 (lab162 paired ratio 1.027; a later lab 1.0006; real gain ~1.3% on d1).
  - THRESH 16 kept (~+1% at d32).
  - Dead on the H200: THRESH 8; XFIRST / XS / TRF / EPISS*; PBP / PBAW; NCW16 (lab165); SMR (setmaxnreg 112/32;
    120 hangs) and deeper wgmma pipelines (xlab57); D1K PPOLL / ENDX / ENDD (lab167).
  - Kept: NOFENCE (xlab59 -0.46% of W time).
  - Run-to-run noise of scored runs: +-1%.
- **Nov 2:**
  - xlab64 W ceilings: the final pass after the grid barrier is 2.6-3.1% of W time (bs32 -3.9, bs128 -3.5,
    bs256 -5.7 us). The start-up gather is off the critical path. Removing epilogues, flushes and dependency waits (x8)
    is SLOWER.
  - lab170: launch and exchange costs are not a lever. Empty kernels of every CTA shape show the same ~5 us fixed
    cost, and store -> poller visibility is 0.35 us.
  - D1K is consumer-bound on the H200: the NOMMA bound is -2.4 us at E=2. NCW16 (+1.6% worse at E=2), ENDB (neutral)
    and D1_PAIR (+12% emulated) don't capture it.
  - lab168: the D1K tail wait is ~2 us (nowaitc 1.10x); IPOLL ~0.
  - xlab71 (bs32 W path): phase-A spread only ~7 us; start-up not critical (local bound -0.06%).
  - lab175: DQA x1.005-1.014, LEAN + DQA x1.007-1.013 (they don't stack).
  - lab176 COMB1P dead.
  - lab177 NCLAIM 3 (+ deeper TMA) dead: end-zone reservation, no stream gain.
  - lab178: CWARM2 / CNTHINT / ONEGEN combos dead. Its end-game trace found ~1 us of serial route chains (the later
    D1_CRED fix).
  - xlab76: GATHC (coalesced gather) and EFIN 2 (barrier-free final) won under grid 80 but were neutral or worse on
    the H200. Not shipped.
  - xlab81: EREL / PFL2 dead. xlab80 (SMID): no SM-class effect. xlab82/84: grid absorption ~75-80%, W32 4-slot
    neutral, w32n3 -0.6%. xlab87: PBRT dead, w32n3 -0.4% replicated. jlab1: JOBC dead.
  - plab2: the A path wins bs 8-20 and the W path wins bs 24/32 (dispatch unchanged), and b0 (the full A build) beats
    W32 at bs32 by > 1%.
  - FINPP confirmed in-layer by the decode-layer A/B (ab192): v32 +0.36, v16 +0.53, d32 +0.56%.

## Local-only verdicts recorded in the plans

- **Grid-80 emulation:**
  - APAIR (paired A units) +3.4..+5.7%: any code added to the A run loop costs 5-10%.
  - PFIN (pre-barrier per-token final) +0.8..+1.7%.
  - GS4MAX +1.5% vs v226.
  - W32 deeper ring +0.7..+1.7%; SHPB (shared phase code) +0.2..+3.4%.
  - ONESTAGE one-stage body: -20.6% W SASS, but spills or +3.5..6.5%.
  - PBP +0.6..+1.3% under grid 80 vs -1.5..-2% native: the H200 sided with grid 80.
  - D1K 2 CTAs/SM +28%.
- **Other local probes:**
  - Dead: DSMEM push bypass, a slim bs<=32 external build (+1%), FINB16 (0..+1.35%), APRE (A-path first-unit B
    prefetch, +1.6..+1.9%), NCW16 on CRED (+2%), D1_STATIC (+2..+3%), XFIRST and EARLYW=1 (+0.5..+0.9%), D1_SUB4
    (+1.5%).
  - D1_SSPR=16 (ssp replicas): +2.0..+2.7% on the bs-1 kernel, placement-proof. From here on every lab carried a null
    control.
- **ncu (grid 80):** the A loop is issue / ALU-bound (no i-cache misses). The W-path loops at bs256 are 61%
  issue-utilized at ~17-18 instructions per word, against a 15.1-cycle ALU floor.
