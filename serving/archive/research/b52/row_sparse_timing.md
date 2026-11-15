# Batch 52 job 3: does the row-sparse MoE dispatch still win over NCCL point-to-point? No, not reliably

**Labels:**
- V = source (Batch 45 NCCL 2.30.7 / torch 2.14 reading; Batch 51 `touched_rows.log`);
- E = estimate.

**Today** (16K rows, per rank, per MoE layer):
- ring all-gather of the 128 MiB expert input (112 MiB in) about 0.35 ms;
- ring reduce-scatter of the partials about 0.35 ms;
- **0.70 ms** in all.

**Row-sparse:**
- **Bytes:** each own-shard row goes only to the ranks its routes touch other than itself: (7/8) x 5.29 = 4.63
  sends per row (V, recorded routing). 2,048 rows x 4.63 x 8 KiB = **74 MiB out and 74 MiB in per rank per
  direction**, about 10.6 MiB per peer.
- **Transport:** torch `all_to_all_single` with split lists becomes 8 send + 8 recv point-to-point ops in one group
  (V).
  - NCCL gives each op `p2pnChannels / 8` channels: 2 at P = 16, 4 at P = 32. 10.6 MiB / 2-4 is 2.65-5.3 MiB per
    channel, under the 16 MB widening threshold, so no widening.
  - Each round's send and receive share their channels, so a CTA splits its warps between the two directions (V,
    `sendrecv.h:106-113`).
  - **Per direction there are 14 (P = 16) or 28 (P = 32) CTAs at about 10-22 GB/s each.** The ring all-gather's
    implied rate, 320 GB/s over 16-24 ring channels, is the same about 15 GB/s per CTA-direction.

| Piece (per MoE layer) | P = 16 | P = 32 |
|---|---|---|
| Dispatch all-to-all: 74 MiB at 14 x 15 GB/s = 210 GB/s, or 28 x 15 capped by NVLink at about 400 GB/s; + 25 us fixed | 0.39 ms | 0.21 ms |
| Pack own rows by destination (gather 74 MiB read + write, about 3.5 TB/s) + copy own touched rows | 0.05 ms | 0.05 ms |
| Index plan (per-destination row lists from the gathered routes; small kernels) | 0.02 ms | 0.02 ms |
| Combine all-to-all (the expert output is already grouped by source rank: no pack) | 0.39 ms | 0.21 ms |
| Owner-side sum of up to 8 contributions per shard row (about 100 MiB traffic, fp32 accumulate) | 0.03 ms | 0.03 ms |
| Host readback of the 8 x 8 split sizes | 0 when it rides lending's counts readback (≥ the lending floor); **about +0.16 ms** of exposed issue time in SP passes below the floor | same |
| **Total** | **0.88 ms (+0.18 vs today: slower)** | **0.52 ms (-0.18: faster)** |

**Verdict:**
- **Between -1.4% and +1.1% tok/s at 32 users, depending on a quantity we do not know** (the judge's point-to-point
  channel count P) and on the per-CTA copy rate. Expected value about 0.
- Batch 51's +1.5..+1.9% assumed the all-to-all runs at NVLink rate; with NCCL's 2-4 channels per peer it does not.
- **Dropped from the ranking.**
- **One conditional reopening:** U's check measures both unknowns for free.
  - If the startup-memory difference gives P = 32 (Batch 50: P = (U - S2 avail-after-capture - 8.32 - 0.3 GB) /
    84 MiB), and U's TTFT gain shows a fast all-to-all (decision kit U1 / U2), the P = 32 column applies: +1.1% at
    best. Even then it ranks below lending v2 (job 1) and single-call lending.
- **Faster point-to-point is possible only through NCCL environment settings** (`NCCL_P2P_NVL_CHUNKSIZE`,
  `NCCL_MIN_P2P_NCHANNELS`). They are set in code before the communicator exists, affect every point-to-point user
  (U's all-to-all included), and are unmeasured on Hopper. Not a lever to bet a check on.
- The copy-engine variant (NCCL's CTA-policy-ZERO all-to-all) needs NCCL ≥ 2.31.2 (Batch 48); the judge has 2.30.7.
