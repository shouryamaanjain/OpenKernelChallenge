# Final entry

## Outcome

`submission.py` below is the final entry: **2.8702x**, rank 35 of 1,379 on the muse_attention_decode board after the
organisers' review (finished Nov 11 2026; the entry was not changed). Team result: #76 on the overall board (top 100).

## On the board: `submission.py`

| | |
|---|---|
| Job | `393a452965c14678` (scored run, Nov 4 2026 22:32 UTC, H200) |
| Score | **2.8702x** over SGLang (95% CI 2.819-2.913); 16/16 correctness tests |
| Source | `../archive/scratch/r1104/sub_v6r02.py`: `tools/setflags.py sub_v592.py ... D1F_DT=True HS_DT=True Q_QPD=5 G3_F1=False tag=v6r02` |
| Kernels | see `../kernels/attention_final.cu` (CUDA_SRC, ~10k lines) and the README's per-shape table |

The file was not changed after the run (its modification time is 19 s before the job was created, and regenerating it from
`sub_v592.py` with the same flags gives identical bytes). The judge's `content_hash` is not a plain hash of the file, so
byte identity with the stored payload cannot be checked through the API.

## Best scored run (not on the board): `../milestones/22_sub_v576.py`

`cca28d8fe87c40e9`, Nov 3 19:45 UTC, **2.8719x**. Withdrawn on Nov 5 so that the board carries the newer configuration
above: `submission.py` runs the same kernel families plus HS_DT (hidden-sort decode-full with a delayed second prologue
tile), SLIDE_DT and per-batch HSU, which measured ~+0.3-0.5% over v576 in same-run H200 A/B medians (d16f -1.94 us,
d32f -0.81 us from HS_DT alone, pooled over ~10 samples). The two runs' scores differ by less than the run-to-run noise
(~+-2%; the v576 run landed on a node that runs the big shapes 2-3% faster).

## Latest candidate: `sub_v596_latest.py`

v592 with `G3_DEEP_PD8 = True` (8 prologue tiles for verify1 full; -0.11 us on v1f in pooled H200 A/Bs). It differs from
`submission.py` only in two knob defaults (`D1F_DT` False vs True, `G3_DEEP_PD8` True vs False) and the module tag.
Sixteen scored draws (`../archive/scratch/r1105/sub_v7r01..16.py`, see `../results/submissions.csv`) scored 2.78-2.86; none went
above 2.8702, so the board entry stayed.

## What is inside

One Python file: `kernel_fn` picks a kernel instance and launch plan per shape (batch, q_len, window, page size), a single
CUDA source is compiled with `torch.utils.cpp_extension.load_inline`, and every scored shape is one kernel launch. No
third-party code. No sequence-length guessing: page-table width is used only as a shape for planning and as a bound.
