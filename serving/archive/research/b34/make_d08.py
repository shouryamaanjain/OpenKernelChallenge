"""Batch 34 diff 08: inventory the two new kernel ops in the existing GPU-free namespace test (test-only).
Checks statically what the added cases assert, because sglang.kernels does not import on the host (no torch):
each target is a top-level def of its group's module, and the capability is cuda min_sm = max_sm = (9, 0).
Writes diffs/08_registry_inventory_tests.diff. Run: python3 -I make_d08.py"""
import ast
import difflib
import pathlib
import re
import subprocess

HERE = pathlib.Path(__file__).resolve().parent
TREE = HERE.parent.parent / "wt-b"
REL = "test/registered/unit/kernels/test_kernels_namespace.py"
RUFF = "/home/ubuntu/.cache/uv/archive-v0/79FqZcbtA8cx42bH/bin/ruff"
OPS = {"moe.muse_spark_nvfp4_experts": "moe/__init__.py", "attention.muse_spark_verify_attention": "attention/__init__.py"}

for op, init in OPS.items():
    text = (TREE / "python/sglang/kernels/ops" / init).read_text()
    block = text[text.index(f'op="{op}"'):]
    block = block[:block.index("\n)\n")]
    module, attr = re.search(r'target="([\w.]+):(\w+)"', block).groups()
    assert module.startswith(f"sglang.kernels.ops.{op.split('.')[0]}."), module
    assert "min_sm=(9, 0), max_sm=(9, 0)" in block, block
    assert "backend=KernelBackend.JIT" in block
    tree = ast.parse((TREE / "python" / (module.replace(".", "/") + ".py")).read_text())
    assert any(isinstance(n, ast.FunctionDef) and n.name == attr for n in tree.body), (module, attr)
    assert sum(f'op="{op}"' in (TREE / "python/sglang/kernels/ops" / g).read_text()
               for g in ("moe/__init__.py", "attention/__init__.py")) == 1
    print(f"{op}: JIT only, target {module}:{attr} defined at top level, SM 9.0 only")

src = (TREE / REL).read_text()
new = src
for old, rep in (
    ('        ("moe.muse_spark_post_expert_finalize", {"triton"}),\n',
     '        ("moe.muse_spark_post_expert_finalize", {"triton"}),\n'
     '        ("moe.muse_spark_nvfp4_experts", {"jit"}),\n'
     '        ("attention.muse_spark_verify_attention", {"jit"}),\n'),
    ('        ("gemm.convrot_int8_fused_linear", (12, 2), False),\n',
     '        ("gemm.convrot_int8_fused_linear", (12, 2), False),\n'
     '        ("moe.muse_spark_nvfp4_experts", (9, 0), True),\n'
     '        ("moe.muse_spark_nvfp4_experts", (10, 0), False),\n'
     '        ("attention.muse_spark_verify_attention", (9, 0), True),\n'
     '        ("attention.muse_spark_verify_attention", (10, 0), False),\n'),
):
    assert new.count(old) == 1, old
    new = new.replace(old, rep)
fmt = lambda t: subprocess.run([RUFF, "format", "--no-cache", "--stdin-filename", REL, "-"], input=t,
                               capture_output=True, text=True, check=True).stdout
assert fmt(src) == src and fmt(new) == new, "not ruff-format clean"
compile(new, REL, "exec")
out = difflib.unified_diff(src.splitlines(True), new.splitlines(True), f"a/{REL}", f"b/{REL}", n=3)
(HERE / "diffs" / "08_registry_inventory_tests.diff").write_text("".join(out))
print("diff 08 written")
