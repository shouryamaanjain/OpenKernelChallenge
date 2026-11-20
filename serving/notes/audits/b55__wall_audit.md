# Batch 55 job 2: the 32-user wall beyond the layer GPU time (and at 4 users)

**Data.**
- Nov 15 judge runs, both patch-M (96756318):
  - check `b85da425`: 32 users, 28,448 tok/s/GPU;
  - scored `724b81b5`: 11,005 / 18,610 / 24,986 / 28,655 at 1 / 4 / 16 / 32 users.
  - Per-rung fields and the startup log read from `rig/logs/judge-*.json`.
- Batch 36's calibrated scheduler model.
- Old rig traces in `rig/prof/`.

**Scripts.** `low_load_gap.py` / `.log` (CPU). Labels: V = read / computed here; M = measured earlier; E = estimate.

## 1. The 32-user wall, reconciled
**Wall = 32 x 1,042,834 tokens / 8 GPUs / 28,655 = 145.6 s** (V). The "100 of 178 s" figure was patch-E. Its pieces, by
Batch 36's model (ensemble median, N = 12, no wall offset; `low_load_gap.log`):

| Part | Seconds | Share | How known |
|---|---|---|---|
| First wave: 145 chunks of 16,384 rows | 92.3 | 63% | TTFT first p90 84.0 s = 0.903 x wave (FCFS, all 32 at t = 0), so 0.641 s per chunk (V / I) |
| Later-turn prefill: about 36 SP batches of about 7K rows + about 15 small ones | 17.1 | 12% | model (S) |
| Decode: about 1,050 steps x about 30 ms | 30.4 | 21% | model (S) |
| Idle | 0.1 | 0% | model |
| **Not explained by the GPU-cost model** | **5.8** | **4.0%** | judge wall - model wall; ensemble 0.9..8.4 s |

**The first wave, bottom-up per layer at 16K rows on a judge rank (patch-M; E unless marked):**

| Item | ms per layer | Source |
|---|---|---|
| Expert kernel, busiest rank (about 25K routes x about 206 ns) | 5.1-5.6 | M: patch-M op on the busiest rank; log "expert stage 5.1 ms" |
| SP collectives (qkv AG 256 MiB, o_proj RS 256 MiB, expert AG 128 MiB, RS 128 MiB) | about 2.0 | intel E3-3: about 0.66 ms per 256 MiB at 355 GB/s |
| qkv GEMM 0.79 + o_proj GEMM 0.41 | 1.2 | M (log, patch-P entry) |
| Pre / post expert projections on the 2,048-row shard | about 0.4 | 2 x 137 GFLOP at about 700 TFLOPS |
| Router, routing, norms, boundaries | about 0.15 | |
| Attention, averaged over 62 layers (16 full at about 37K average context with 16 heads per rank, 46 sliding) | about 1.2 | FLOPs at about 600 TFLOPS (FA3, M Nov 14) |
| **Sum** | **about 10.1-10.6** | x 62 = **0.63-0.66 s per chunk**, against 0.641 observed |

**Per-chunk work outside the 62 layers (E):**
- the drafter's context path: about 5-6 ms per chunk, about 1%:
  - aux-hidden SP gather of 1.34 GB, about 3 ms;
  - split fc, about 2 ms;
  - draft KV, about 0.5 ms;
- embedding / last-token logits: about 1 ms;
- the HiCache write-through: about 138 MB per rank per chunk to the host, on its own stream, hidden except for its SM
  staging kernel and HBM reads.

**Conclusion (E): the first wave is GPU-bound.**
- Layer GPU time explains it within the ±5-10% error of the bottom-up sum.
- Check 1 (Nov 15) showed the same thing from the other side: graph-captured SP was not faster than eager, so a 16K
  chunk loses nothing to Python.
- The non-layer GPU work per chunk is about 1-1.5%, i.e. 1-1.5 s of the 92 s.

**So the 32-user wall that is NOT layer GPU time is about 7-10 s of 146 s (5-7%; E):**
- the model's unexplained 5.8 s (4%). It is no longer a "per-forward overhead" guess: per-step host gaps in decode
  are about 2% in the old bs32 trace, about 0.6 s;
- the start (32 x 520 KB request bodies parsed before the first chunk) and the tail;
- about 1-1.5 s of drafter / non-layer work in the first wave;
- an unknown part of the about 95 ms fixed cost per later-turn SP batch (36 x 95 ms = 3.4 s). That part is
  collective latency x 6 x 62, small-call expert inefficiency, and some host time.

## 2. At 4 users (and 1)
**The GPU-cost model over-predicts the low loads**, so the judge numbers cannot isolate host time there
(`low_load_gap.log`):
- 4 users: model 59.2 s vs judge 56.0 s (-5.7%);
- 1 user: model 32.1 s vs 23.7 s.
- Its decode-step constant (12.7 ms) was fitted at 16-32 users and is too high for 1-4 requests.

**Direct evidence instead (old trees, one-rank rig, `rig/prof/*.sqlite`, recomputed here, V):**
- GPU busy 97.3% in decode at 4 requests (`bs4`) and 98.0% at 32 (`bs32`);
- 92.2% over a multi-turn window at 8 conversations (`mt8`). Only 0.15 s of its 5.71 s are gaps > 1 ms, so the rest
  is sub-millisecond launch / glue gaps, not host stalls.

**Per later turn at 1 user** (`logs/anatomy-L20.out`, 20-layer rank, 74K context):
- about 14 ms from the client's send to `request_received`; R's API rider takes this to about 6.5 ms;
- about 3 ms dispatch to forward;
- about 12 ms between first token and `prefill_finished`: the drafter's extend, the radix insert and the HiCache
  write, unseparated;
- about 2 ms to send.
- So about 25-30 ms of server-side non-GPU latency per turn. At 4 users the other users' work hides most of it; at
  1 user the GPU idles through it.

**Estimate (E):** non-GPU wall about 3-8% at 4 users, about 5-10% at 1 user. The harness's own think time between
turns comes on top at 1 user and is outside our control.

## 3. What could move it: launch flags not on the fixed list, and what is already closed
**Fixed list** (`serving/flags`): it does NOT include `--enable-hierarchical-cache`, `--hicache-write-policy`,
`--tokenizer-worker-num`, `--stream-interval`, `--schedule-policy`, `--page-size`, `--warmups`,
`--num-continuous-decode-steps`, `--enable-mixed-chunk`.

**Ranked by expected gain per rig hour:**
1. **`--no enable-hierarchical-cache` (and drop `--hicache-size`).**
   - **Mechanism:** this workload never reads the host tier back at 32 users. The KV pool holds 3,604,554 tokens (V,
     startup log) against 2.75M of demand at the end (M). Yet write-through copies every prefilled token (about
     8.4 KB per token per rank) through the staging kernel.
   - **Measured on the 20-layer rank rig on Nov 13** (after the run-copy backport): warm 74K TTFT -1.9%, six
     back-to-back prefills -1.4% (M).
   - **Predicted:** 32 users +0.6..+1.5%, 4 users +0.4..+1% (E, with the 40% transfer discount at the low end). Score
     +0.3..+0.8%.
   - **Risks:**
     - `cache_hit` < 0.92 if the GPU pool evicts conversations still alive. Not at 32 users; at 16 users only
       finished ones.
     - The judge must accept the switch. It is not on the fixed list; `--hicache-size` alone was accepted when the
       tier was off (M, Nov 13 rig).
   - **Rig, about 1 h:** an A/B of the current tree (V2 / U) on the 20-layer `-rank32` rig. Measure 74K warm TTFT and
     a 32-conversation x 6-turn run (`tests/run_interval_ab.sh` style), and confirm the later-turn cache hits stay
     intact.
   - **Not closed anywhere in RESEARCH_LOG**; the memory note calls it "low priority, bundle later".
2. **A current-tree GPU-busy measurement at 32 conversations** (`rig/prof_turns.sh NAME LOG 32 74160 6` on the
   20-layer rank rig, plus the GPU-busy / gap query used here).
   - It decides whether the 4% unexplained is host time at all. The newest such trace (`mt8`, Nov 12) predates
     SP / patch-M / the gate.
   - About 1 h, information only. If GPU busy ≥ 97%, stop looking at host work for the 32-user rung.
3. **The later-turn anatomy on the V2 / U tree** (`tests/run_later_turn_anatomy.sh 20 <tree>`, about 0.5 h).
   - It splits the 12 ms after the first token (drafter extend vs radix insert vs HiCache write) by repeating with
     `NO_HICACHE=1`.
   - At 1 user that is 24 x 12 ms = 0.3 s of a 23.7 s rep (+1.2% at 1 user, about +0.15% score) if most of it is the
     write.
   - It also shows what item 1 buys at low load.
4. **The drafter's aux-hidden gather** (patch, not a flag).
   - Under SP every rank gathers 5 x 8,192-wide aux states (1.34 GB per 16K chunk) for the split fc.
   - Alternative: run fc on the shard's rows with the full fc weight (+0.6 GB per rank) and gather its 8,192-wide
     output (268 MB).
   - About -3 ms per chunk: about +0.3% at 32 users (E). The rig can time the GEMM; only the judge times the gather.
5. **`--tokenizer-worker-num 2`.**
   - When the slot gate releases about 12 requests at once, their about 520 KB `/generate` bodies are parsed on one
     event loop (about 6 ms each after R's rider).
   - Parallel tokenizer managers shorten that burst, so batches form a little sooner.
   - ≤ +0.3% (E). Risk: multi-tokenizer mode with DFLASH + streaming is untested (it could crash the server). Rig 1 h,
     functional.
6. **First-use costs at the first eager SP chunk:**
   - the TP group's torch NCCL communicator: about 0.3-2 s once per server (intel Batch 49);
   - cuBLAS / allocator growth.
   - A custom warmup (`--warmups` + a registered function in the patch), or warming the communicator in
     `post_load_weights`.
   - It only hits the first 1-user rep: about +0.05..+0.1% score.

**No effect or closed, do not redo:**
- **`--num-continuous-decode-steps`:** no reader in this tree (V: grep), so a no-op.
- **`--enable-mixed-chunk`:** forced off with speculative decoding (V: `speculative_hook.py`).
- **`--page-size` > 1:** our verify-attention kernel needs page size 1, so it would fall back to stock.
- **`--enable-dynamic-batch-tokenizer` / text tokenization cache:** the harness sends ids (closed in RESEARCH_LOG).
- **`--stream-interval`:** decode GPU busy is already 97-98%; it risks how the harness times the first token. Skip.
- **`--schedule-policy lpm`:** at 32 users all first turns arrive at once; it reorders without saving work.
- **Closed in RESEARCH_LOG:**
  - larger prefill chunks (per-chunk fixed about 0.5%, eager);
  - `--enable-nccl-nvls`; `--prefill-decode-interval`;
  - `SGLANG_SPEC_TP_SYNC`; batched draft-KV writes;
  - SP inside prefill graphs (check 1 -0.1%);
  - `--layernorm-sp-min-tokens` below 4,096;
  - a single later-turn prefill;
  - router GEMM swap;
  - write_back instead of write_through (finished conversations are written at eviction anyway; dropping the tier
    is the variant that removes the copies).

**Bottom line.** At 32 users only about 5-7% of the wall is not layer GPU time, and at most half of it is reachable
by flags. The one flag worth a rig hour now is (1), dropping the host KV tier: about +0.3..+0.8% score. Everything
else is ≤ 0.3% or information.
