"""Batch 34 diff 02: expert-kernel comments that describe history or contradict the code (comment-only).
Writes diffs/02_kernel_comments.diff and variants/d02/. Run: python3 -I make_d02.py"""
import difflib
import pathlib
import shutil

HERE = pathlib.Path(__file__).resolve().parent
TREE = HERE.parent.parent / "wt-b"
D = "python/sglang/kernels/jit/csrc/muse_spark/"


def rep(text, old, new):
    assert text.count(old) == 1, old[:90]
    return text.replace(old, new)


src = (TREE / D / "nvfp4_experts.cuh").read_text()
k = rep(src, """// Consumer warps 1-7 build the per-expert pair lists while warp 0 builds the schedule (it was on the consumers'
// start-up path, ~1.3 us of cold code). Same order as one list per expert in pair order; offsets from the counts
// directly.
""", """// Consumer warps 1-7 build them while warp 0 builds the schedule, which keeps ~1.3 us of cold code off the
// consumers' start-up path; offsets come straight from the counts.
""")
k = rep(k, """    // the expert's W13 count, polled in L2 by one lane (the helper's flag adds a poll period and a hop)
    // (not polled: the rows' sentinels tell complete rows from unwritten ones, and at the handoff the count is
    // almost always complete already, so the poll was one more round trip behind the in-flight weights)
""", """    // No W13 count poll: the rows' sentinels tell complete rows from unwritten ones, and at the hand-off a poll
    // would put one more round trip behind the in-flight weights.
""")
var = HERE / "variants" / "d02"
var.mkdir(parents=True, exist_ok=True)
for f in (TREE / D).glob("nvfp4_experts*.cuh"):
    shutil.copy(f, var / f.name)
(var / "nvfp4_experts.cuh").write_text(k)
out = difflib.unified_diff(src.splitlines(True), k.splitlines(True), f"a/{D}nvfp4_experts.cuh", f"b/{D}nvfp4_experts.cuh", n=3)
(HERE / "diffs" / "02_kernel_comments.diff").write_text("".join(out))
print("wrote diffs/02_kernel_comments.diff")
