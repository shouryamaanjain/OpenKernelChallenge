#!/usr/bin/env python3
"""PL9q11c (lead, from research/b102/static-memory.md item E1): cap the drafter's fc gatherer at 8,192 rows. With 6b
every SP pass gathers its projected rows itself (DFlashDraftModel.project_target_hidden returns them before the
gatherer), so only non-SP passes (< the SP threshold, 4,096 by default) and decode / verify rows reach it; a call with
more rows than the cap takes MultimemAllGatherer's NCCL path (stock triton_symm_mem_ag.py:495-521, same values).
The symmetric buffer (triton_symm_mem_ag.py:334-336, max_tokens x hidden bf16) shrinks from 49,152 to 8,192 rows.
Also condenses two of 6b's comments in the same file and one docstring in muse_spark.py (prose, for patch room).
    gather_cap.py TREE"""
import sys

DFLASH = [
    ("""            # Rows are the injected target tokens, up to a prefill chunk.
            self._fc_gatherer = MultimemAllGatherer(
                max_tokens=recommended_max_tokens(include_prefill=True, floor=512)
            )""",
     """            # Non-SP rows only (< 4,096 or decode; SP passes gather projected rows). The cap
            # is arbitrary; more rows take the NCCL path, same values.
            rows = min(recommended_max_tokens(include_prefill=True, floor=512), 8192)
            self._fc_gatherer = MultimemAllGatherer(max_tokens=rows)"""),
    ("""            # Rows a sequence-parallel pass projected on their ranks (shard_projection).""",
     """            # Rows an SP pass projected on their ranks (shard_projection)."""),
]
MUSE = [
    ('''        """This rank's BF16 experts over an SP pass: a cuBLAS GEMM pair per expert on
        its rows, the fused path's activation and finalize, a block of routes and of rows
        at a time (a fifth of the fused path's scratch at 16,384 rows)."""''',
     '''        """This rank's BF16 experts over an SP pass: a cuBLAS GEMM pair per expert, the
        fused path's activation and finalize, in blocks (a fifth of its scratch at 16,384 rows)."""'''),
]


def apply(text, edits):
    for old, new in edits:
        assert text.count(old) == 1, old[:60]
        text = text.replace(old, new)
    return text


if __name__ == "__main__":
    root = f"{sys.argv[1].rstrip('/')}/python/sglang/srt/models"
    for name, edits in (("dflash.py", DFLASH), ("muse_spark.py", MUSE)):
        path = f"{root}/{name}"
        fixed = apply(open(path).read(), edits)
        open(path, "w").write(fixed)
    print("gather cap applied")
