"""Write split.diff (host split) and split_ptx.diff (host + primitives split) against the snapshot in base/,
including the Python op's cuda_files change. Run: python3 -I make_diff.py"""
import difflib
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
KDIR = "python/sglang/kernels/jit/csrc/muse_spark/"
OP = "python/sglang/kernels/ops/moe/muse_spark_nvfp4_experts.py"
base_k = (HERE / "base/nvfp4_experts.cuh").read_text()
base_op = (HERE / "base/muse_spark_nvfp4_experts.py").read_text()
old = 'cuda_files=["muse_spark/nvfp4_experts.cuh"],'
assert base_op.count(old) == 1
new_op = base_op.replace(old, 'cuda_files=["muse_spark/nvfp4_experts_launch.cuh"],')


def udiff(path, a, b, new=False):
    lines = difflib.unified_diff(
        a.splitlines(True), b.splitlines(True), "/dev/null" if new else "a/" + path, "b/" + path, n=3
    )
    head = f"diff --git a/{path} b/{path}\n" + ("new file mode 100644\n" if new else "")
    return head + "".join(lines)


for variant, out in (("host", "split.diff"), ("host_ptx", "split_ptx.diff")):
    d = HERE / "split" / variant
    parts = [udiff(KDIR + "nvfp4_experts.cuh", base_k, (d / "nvfp4_experts.cuh").read_text())]
    for f in sorted(p.name for p in d.glob("nvfp4_experts_*.cuh")):
        parts.append(udiff(KDIR + f, "", (d / f).read_text(), new=True))
    parts.append(udiff(OP, base_op, new_op))
    (HERE / out).write_text("".join(parts))
    print(out, sum(len(p.splitlines()) for p in parts), "lines")
