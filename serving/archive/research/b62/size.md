# Batch 62 job 3: trimming the one-launch change

**Who and how:** helper (Opus 5.5), with the Batch 60 / 61 method (`build_patch.sh`-equivalent; V4 and W2 reproduce
byte for byte).

**The freeze:** wt-j's change at 20:22:24 UTC, 48,741 B, sha256 4c118543... (`nvfp4_experts.cuh` was saved at 20:18 with
R2). `trim.diff` applies to wt-j's working tree as of 20:28.

## The comment trim: only 661 B (V)

`diet/trim.diff` (14,076 B, comments only):
- `nvfp4_experts_routes.cuh` -304 B and `nvfp4_experts.cuh` -357 B: 479 B from the change's own comments, 182 B from
  older ones in the same file;
- compiled code identical: comment-stripped token compare, and `gcc -fpreprocessed -dD -E -P`;
- clang-format clean;
- every old -> new wording is in `diet/trim_wording.txt` (14 blocks). I read them: each keeps its fact (the launch fill
  bound, kernel order and outputs, the distinct-ids precondition, the two-launch `static_assert`, the combine's
  prefetch chain).

**Why not 4-6 KB:**
- The routes file's +5.6 KB is mostly code: 2,920 B of comments in 10,975 B.
- Almost all of the change's roughly 5 KB of comment text is the kind the rules keep: kernel order and outputs,
  layouts, preconditions, the atomicMin reasoning, Python mirrors.
- One-liners and Doxygen on exported functions are off-limits.

## Sizes (limit 400,000 B)

| Stack | Untrimmed | Trimmed |
|---|---|---|
| wt-j alone | 401,993 (over 1,993) | 401,332 (over 1,332) |
| wt-j + a + c + c3 + c4 | 398,481 | **397,820 (2,180 under)** |
| wt-j + a + c + c2 + c3 + c4 (= V5) | 396,231 | **395,570 (4,430 under)** |
| W2 + change | 403,986 (over) | 403,325 (over 3,325) |
| W2 + change + c2 | 401,736 (over) | 401,075 (**over 1,075**) |
| W2 + change + b (= W3) | 378,700 | **378,039** |
| **U + change** (computed, see below) | 399,138 (862 under) | **398,477 (1,523 under)** |

**U + change, computed (V by construction).**
- The four files the change touches are byte-identical in snap-U1 and snap-V4. Checked by sha256: 0d2fba86 / faf60dec
  / bbc62528 / 7e092eea in both.
- The change's patch sections are therefore the same on top of U as on top of V4. So the size is U (391,284) + the
  change's delta: +7,854 untrimmed, +7,193 trimmed.
- Have the helper's `measure.py` confirm it before building.

## What this means
- **With lending:** W3 = W2 + change + b, 378,039 B. Nothing else needed.
- **Lending inert or broken, B2 working:** use **U + change**, not W2 + change. Without lending, W2's extra over U is
  inert lending code, the pull, the early gather and the warm-up. **U + change fits as is** (398,477 B trimmed, 1.5 KB
  under).
- **Neither:** V5 = V4 + change + a / c / c2 / c3 / c4, 395,570 B (4.4 KB under).
- **W2 + change without b** stays 1,075 B over even trimmed. Code-level options, none done:
  - a shared `__device__` prologue for `route_counts_kernel` / `route_starts_kernel` (ids load, mask, ballots;
    about -250..-400 B);
  - storing each chunk's per-warp masks (1 KB per chunk) in kernel 1 for kernel 3, which removes kernel 3's prologue
    (about -400 B) and one pass over the ids.

  Together still short of 1.1 KB with margin. Not worth it while U + change covers that case.

**Files** (`research/b62/diet/`):
- `trim.diff`;
- `wt-j+trim+a-c-c3-c4.diff`, `wt-j+trim+a-c-c2-c3-c4.diff`;
- `wt-i+change-trimmed+b.diff` (W3);
- `wt-i+change-trimmed.diff` and `+c2.diff` (these do not fit);
- `trim_wording.txt`, `measure.py` / `.log`.
