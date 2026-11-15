"""Batch 41 F1: format the research copies with the tree's pre-commit pins, build f1.diff against wt-b, dry-run it.

    python3 -I make_f1.py
Reads wt-b, writes only under research/b41/f1/. Python formatting uses ruff 0.15.1 (--isolated: the tree has no
ruff config, so defaults are the tree's settings) and isort 7.0.0 with the tree's .isort.cfg; the .cuh uses
clang-format 20.1.7 with the tree's kernels/jit/.clang-format.
"""
import difflib
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
TREE = pathlib.Path("/home/ubuntu/okc-work/serving/wt-b")
RUFF = "/home/ubuntu/.cache/uv/archive-v0/79FqZcbtA8cx42bH/bin/ruff"  # 0.15.1
ISORT = "/home/ubuntu/.cache/uv/archive-v0/F2f4-Uqn_vCFsNC1/bin/isort"  # 7.0.0
CLANG = HERE.parents[1] / "b25" / "venv" / "bin" / "clang-format"  # 20.1.7
STYLE = TREE / "python/sglang/kernels/jit/.clang-format"
FILES = [
    "python/sglang/kernels/jit/csrc/muse_spark/rms_norm_torch_order.cuh",  # new
    "python/sglang/kernels/ops/layernorm/muse_spark_rms_norm.py",  # new
    "python/sglang/kernels/ops/layernorm/__init__.py",
    "python/sglang/srt/layers/muse_spark/muse_spark_layers.py",
]


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def main():
    ok = True
    for rel in FILES:
        path = HERE / "tree" / rel
        if rel.endswith(".py"):
            for cmd in ([RUFF, "format", "--isolated", "--no-cache", str(path)],
                        [ISORT, "--settings-path", str(TREE / ".isort.cfg"), str(path)]):
                r = run(cmd)
                ok &= r.returncode == 0
                if r.returncode:
                    print(cmd[0], r.stdout, r.stderr)
            r = run([RUFF, "check", "--isolated", "--no-cache", "--select=F401,F821,F823,UP037", str(path)])
            print(f"ruff check {rel.rsplit('/', 1)[1]}: {'clean' if r.returncode == 0 else r.stdout}")
            ok &= r.returncode == 0
            r = run([sys.executable, "-I", "-c", "import ast, sys; ast.parse(open(sys.argv[1]).read())", str(path)])
            ok &= r.returncode == 0
        else:
            src = path.read_text()
            r = run([str(CLANG), f"--style=file:{STYLE}", f"--assume-filename={rel}"], input=src)
            ok &= r.returncode == 0
            path.write_text(r.stdout)
            ascii_ok = all(ord(c) < 128 for c in r.stdout)
            print(f"clang-format {rel.rsplit('/', 1)[1]}: {'reformatted' if r.stdout != src else 'clean'}, "
                  f"ASCII only: {ascii_ok}")
            ok &= ascii_ok
    out = []
    for rel in FILES:
        old = (TREE / rel).read_text().splitlines(True) if (TREE / rel).exists() else []
        new = (HERE / "tree" / rel).read_text().splitlines(True)
        out += difflib.unified_diff(old, new, f"a/{rel}" if old else "/dev/null", f"b/{rel}", n=3)
    diff = "".join(out)
    (HERE / "f1.diff").write_text(diff)
    r = run(["patch", "-p1", "--dry-run", "-s", "-i", str(HERE / "f1.diff")], cwd=TREE)
    clean = r.returncode == 0 and not r.stdout.strip()
    ok &= clean
    plus = sum(line.startswith("+") and not line.startswith("+++") for line in out)
    minus = sum(line.startswith("-") and not line.startswith("---") for line in out)
    print(f"f1.diff: {len(FILES)} files, +{plus} -{minus}; dry run against wt-b: {'clean' if clean else r.stdout + r.stderr}")
    print("RESULT:", "ok" if ok else "FAILED")


if __name__ == "__main__":
    main()
