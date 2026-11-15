# Batch 49 job 4: the lending floor (`_SP_LENDING_MIN_TOKENS`)

**Labels:**
- V = source;
- M = your bench;
- E = estimate;
- S = Batch 36 calibrated wall model (check-3 configuration, `min-free-slots-delay=12`).

## SP forward sizes at 32 users (S, with V for padding)
- **First wave:** 145 chunks of 16,384 rows. FCFS packs all 32 first prompts back to back, so every chunk is full
  except the very last one.
- **Later turns:**
  - about **40 SP batches of 6,100-6,200 rows** (about 8.1 requests x about 760 new tokens), 0.37-0.41 s each;
  - about 17 replicated batches of 2,000-2,400 rows (below the 4,096-row SP threshold: never lend).
- **Padding (V):** SP pads to `tp x 4` = 32 rows (`_padding_multiple`, layernorm_sp.py:176), so these batches stay at
  about 6,112-6,208 rows.
  - A floor of 6,144 therefore catches only about half of them (E: uniform spread).
- **Side finding (V):** R's pipelining splits a pass only when rows x 16 KB ≥ 2 x 64 MiB, i.e. at ≥ 8,192 rows
  (`_sp_parts`). The later-turn SP batches run unpipelined.
  - My Batch 48 R prediction counted -0.2..-0.5 s there.
  - **Corrected R: 29,000-29,550 tok/s/GPU** (was 29,100-29,650); TTFT first unchanged.
  - S shifts by the same -0.1..-0.3%.

## Net gain per MoE layer by pass size
**Model:**
- Slowest rank's expert time E(T) is about 0.275 us x T on the judge: the bench's ~0.305 us per row at 16K, times
  0.9 for H200 (E).
- Lending factor f(T) from your bench (M): 0.94 / 0.80 / 0.83 / 0.79 / 0.83 at 4,096 / 6,144 / 8,192 / 12,288 /
  16,384; 5,120 interpolated as 0.87.
- Host cost: about 0.27 ms per lending layer (0.11 plan + 0.16 issue after the bincount sync). Of that, the
  expert-input gather in flight (0.35 ms x T / 16,384) hides part.

| Rows | E(T) ms | Saved (1 - f) x E | Host exposed | **Net per layer** |
|---|---|---|---|---|
| 4,096 | 1.13 | 0.07 | 0.18 | **-0.11 ms** |
| 5,120 | 1.41 | 0.18 | 0.16 | **+0.02** |
| 6,144 | 1.69 | 0.34 | 0.14 | **+0.20** |
| 8,192 | 2.25 | 0.38 | 0.10 | **+0.29** |

- **Break-even is about 5,000 rows (E).**
- Below about 4,500 rows lending loses: the plan's gain is small (f = 0.94) and the host sync is barely hidden.

## Expected 32-user gain of each floor (vs 8,192 today)
| Floor | Later-turn SP batches lent | Wall | tok/s/GPU | TTFT later p90 |
|---|---|---|---|---|
| 6,144 | about 22 of 40 (those padded to ≥ 6,144) | -0.25 s (22 x 60 x 0.20 ms) | **+0.2%** | about -0.03 s |
| **5,120** | all about 40 | -0.45..-0.5 s | **+0.35%** | about -0.05 s |
| 4,096 | all 40, plus the few 4,096-5,119-row batches at a loss | about -0.45 s | +0.3% | about -0.05 s |

- **The first wave is unaffected:** its chunks are already ≥ 8,192 rows.
- **Other loads:** at 16 users and below, later-turn batches are about 2-3K rows (non-SP), and first turns are 16K
  chunks (already lent). The floor changes nothing there.
- **Score:** about +0.1..+0.18% (half the 32-user gain; E).

## Recommendation
- **Use 5,120, with a cost-based justification in the comment:** "measured: below about 5K rows the expected saving
  is under the plan's host cost (0.27 ms per layer)". Do not justify it from the judge's batch sizes ("nothing
  special-cased to the workload").
- The cleaner long-term form is a formula: lend when `(busiest - mean) x ns_per_route > host_cost` on the gathered
  counts. But that needs the counts, i.e. the very sync it is meant to avoid, so a row floor stays.
- **Priority: low.** +0.35% at one load. Fold it into the next lending build.
- **If you test it on the H100:** the bench at 5,120 and 6,144 rows is the number that matters. f(5,120) is
  interpolated here.
