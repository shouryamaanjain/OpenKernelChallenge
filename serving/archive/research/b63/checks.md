# Batch 63 job 3: sizes, and the layout trees' memory

## (a) Sizes confirmed (helper, `measure.py`; wt-j freeze 20:36:41 UTC, sha 4c118543..., unchanged since 20:22)

**Baselines:**
- snap-U1 is a plain directory. Its scratch index was rebuilt from base 297e54fd by hashing every file, and it
  reproduces `patch-U.diff` (391,284 B) byte for byte.
- The four kernel files are byte-identical in snap-U1 and wt-j's index.

| Stack | Patch | Headroom | Diff (`research/b63/diet/`) |
|---|---|---|---|
| UL = U + change + trim | **398,477 B** (as computed) | 1,523 B | `UL.diff` (apply from snap-U1's root) |
| UL untrimmed | 399,138 B | 862 B | `UL-untrimmed.diff` |
| W3 = W2 + change + trim + b | **378,039 B** | 21,961 B | `W3.diff` (apply from wt-i's root) |
| W3 untrimmed | 378,700 B | 21,300 B | `W3-untrimmed.diff` |

All diffs pass `git apply --check` / `apply` on scratch copies and `--cached --check` on the index, and are clang-format /
ruff / isort clean.

- **Memory of the layout trees (W3 / V5 / UL):** they add 0.63 GB of scratch before KV sizing. Keeping the KV pool
  takes `mem-fraction` raised by about +0.005 (0.63 GB of 141 GB), or the route-row MAXM lowered to 16,384 (+0.42 GB).
  T (no host tier) does not change device KV. Their over_stock reads against their parent's plus 0.63 GB.
