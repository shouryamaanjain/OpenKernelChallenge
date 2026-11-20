---
name: okc-serving-memory-calibration
description: "OKC serving: how to predict the judge's memory reading from a rig allocation recording (alloc_replay at the judge's rows), the calibration constants, and the BF16-layer blind spot of the rig models (Nov 17)"
metadata:
  type: project
---

**Blind spot (found Nov 17 by the idea helper):** the real model's layers 0 and 61 have BF16 experts that run stock's Triton path with 320 KiB of scratch per row in an SP pass (5.1 GiB per 16,384-row part). The standard rig model `-e128h64` is all-NVFP4, so every memory number measured on it misses that block. Rig models with BF16 layers: `-e64b2` (first + last layer; 16 experts per rank at TP4, so launch WITHOUT `--layernorm-sp-lend-experts`), `-e64b-real` is unusable for pairs (uniform logits, two launches differ).

**How to predict a judge memory reading:**
1. Record on the BF16 model at half the judge's part size: `EXTRA_ENV="RIG_ALLOC_TRACE=/work/serving/rig/alloc/<tag>" MODEL=-e64b2 CHUNK=16384 tests/varied_mem.sh TREE TAG --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull`.
2. Replay at the judge's rows, one policy per process, a rank without shim checks: `docker exec okc-serve python3 /work/serving/rig/analysis/alloc_replay.py /work/serving/rig/alloc/<tag> --rank 1 --ladder --scale 2 --policy soft:7.0 [--users 32 --reps 1]` (`soft:G` = the tree's pass bound, `none` = no bound; `--users 32 --reps 1` = what a fresh 32-user check sees; default ladder = 1/4/16/32 users x 3).
3. Reading [GB over stock] = 1.4 + (peak reserved GiB over the first pass's start - 17.6) x 1.074 - 1.47 x (0.73 - mem_fraction) / 0.01. Anchors: PL5's 32-user check +1.4 GB at 0.73 = unbounded replay +17.6 GiB; fits V9 (-10.3 / -8.6), R (-9.6), S2 (-10.4), U at 0.78 (-3.9) within ~1.7 GB.

**Numbers (Nov 17):** live peak of a two-part pass = taps + hidden + the second part's BF16 scratch: PL9q1 241-245 KB per row (7.7 GiB at 32,768 rows; one-part passes 408 KB per row), four slices (PL9q4) 175-179 KB per row. Bounded cache: PL9q1 +10.0..10.8 GiB with ~2 trims per large pass, PL9q4 +9.0..9.4 with ~0.2; unbounded PL9q1 +22..25 GiB at the 32-user rung (the Nov 17 +13.5 GB event). `analyze` mode: `--analyze` prints live peak per pass.

**Why:** an hour was lost on Nov 17 to a wrong calibration (back-computing a check's peak from the ladder's growth). **How to apply:** measure the fresh-check replay directly before changing a memory flag or gate; use the BF16 model for anything about memory. Related: [[okc-serving-pipelined-sp]], [[okc-serving-local-env]].

**Caveat found Nov 18 (read before using the recipe above):** `-e64b2` has 16 local experts per rank, so its NVFP4 layers run the STOCK Marlin chain (`cache2` 64 KiB + `cache13` 128 KiB a row per layer-part) instead of the judge's persistent expert kernel with static scratch. The formula's anchors were fitted on such recordings, so it still maps an `-e64b2` replay to a judge reading for trees of the same structure (it held for PL9q1: predicted -6 +- 1, judged -6.8), but DIFFERENCES between trees whose pass composition changes (6b's taps, by-expert thresholds, bounds) are distorted by those caches and their fragmentation. For a difference, record both trees on the kernel-path model `-e128h64bl` (128 experts, 16 + 2 heads a rank, BF16 experts in the last layer; quarter scale: `research/b98/mem_lib_q.sh`), take the delta of peak reserved, and add it to the judge's actual reading of the reference tree. My reading for the Nov 19 run (PL9q9 + D): the -3.3..-5.6 GB prediction is from Marlin-path recordings, the judge has no Marlin caches in its allocator cache, so the reading should land at the low end or below.
