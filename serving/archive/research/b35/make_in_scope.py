"""Batch 35: combine the Batch 34 diffs that may go in the challenge patch (files under python/sglang/, not
srt/model_loader/, source and JSON only) into in_scope.diff against wt-b, rebuild applied/ from wt-b plus that one
diff, and run the repo's pre-commit formatters on the touched files at the pinned versions.
Run: python3 -I make_in_scope.py"""
import difflib
import pathlib
import shutil
import subprocess

HERE = pathlib.Path(__file__).resolve().parent
TREE = HERE.parent.parent / "wt-b"
B34 = HERE.parent / "b34" / "diffs"
STAGE, APPLIED = HERE / "stage", HERE / "applied"
RUFF = "/home/ubuntu/.cache/uv/archive-v0/79FqZcbtA8cx42bH/bin/ruff"  # 0.15.1, the pre-commit pin
ISORT = "/home/ubuntu/.cache/uv/archive-v0/F2f4-Uqn_vCFsNC1/bin/isort"  # 7.0.0, the pre-commit pin
CLANG = HERE.parent / "b25" / "venv" / "bin" / "clang-format"  # 20.1.7, the pre-commit pin
CSRC = "python/sglang/kernels/jit/csrc/muse_spark/"
# compile inputs copied alongside, edited or not: the expert headers include each other, and the attention build
# compiles from applied/ too
EXTRA = [CSRC + n for n in ("nvfp4_experts.cuh", "nvfp4_experts_ptx.cuh", "nvfp4_experts_launch.cuh",
                            "nvfp4_experts_routes.cuh", "verify_attention.cuh")]
STYLE = "python/sglang/kernels/jit/.clang-format"


def allowed(rel: str) -> bool:
    return (rel.startswith("python/sglang/") and not rel.startswith("python/sglang/srt/model_loader/")
            and rel.endswith((".py", ".cuh", ".cu", ".h", ".json")))


def touched(diff: pathlib.Path) -> list[str]:
    return [l[6:].strip() for l in diff.read_text().splitlines() if l.startswith("+++ b/")]


def fresh(dst: pathlib.Path, rels) -> None:
    shutil.rmtree(dst, ignore_errors=True)
    for rel in rels:
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(TREE / rel, dst / rel)


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


diffs = sorted(B34.glob("0*.diff"))
chosen, dropped = [], []
for d in diffs:
    files = touched(d)
    (chosen if all(allowed(f) for f in files) else dropped).append(d)
    assert all(allowed(f) for f in files) or not any(allowed(f) for f in files), (d.name, "mixed scope")
print("in scope:", [d.name[:2] for d in chosen], "| out of scope:", [(d.name[:2], touched(d)) for d in dropped])

rels = sorted({f for d in chosen for f in touched(d)})
fresh(STAGE, set(rels) | set(EXTRA) | {STYLE})
for d in chosen:
    r = run(["patch", "-p1", "-s", "--no-backup-if-mismatch", "-i", str(d)], cwd=STAGE)
    assert r.returncode == 0, (d.name, r.stdout, r.stderr)
out = []
for rel in rels:
    a, b = (TREE / rel).read_text().splitlines(True), (STAGE / rel).read_text().splitlines(True)
    out += difflib.unified_diff(a, b, f"a/{rel}", f"b/{rel}", n=3)
(HERE / "in_scope.diff").write_text("".join(out))
shutil.rmtree(STAGE)

# the combined diff, applied by itself to wt-b (dry run in place) and to fresh copies (applied/)
r = run(["patch", "-p1", "--dry-run", "-s", "-i", str(HERE / "in_scope.diff")], cwd=TREE)
print("dry run against wt-b:", "clean" if r.returncode == 0 and not r.stdout.strip() else (r.stdout, r.stderr))
fresh(APPLIED, set(rels) | set(EXTRA) | {STYLE})
r = run(["patch", "-p1", "-s", "--no-backup-if-mismatch", "-i", str(HERE / "in_scope.diff")], cwd=APPLIED)
assert r.returncode == 0 and not r.stdout.strip(), (r.stdout, r.stderr)
plus = sum(l.startswith("+") and not l.startswith("+++") for l in out)
minus = sum(l.startswith("-") and not l.startswith("---") for l in out)
print(f"in_scope.diff: {len(rels)} files, +{plus} -{minus}, {len(''.join(out).encode())} bytes")
for rel in rels:
    print("  ", rel)

py = [rel for rel in rels if rel.endswith(".py")]
cuh = [rel for rel in rels if rel.endswith(".cuh")]
ok = True
for label, tree in (("wt-b", TREE), ("applied", APPLIED)):
    files = [str(tree / rel) for rel in py]
    checks = {
        "ruff format": run([RUFF, "format", "--no-cache", "--check", *files]),
        # the pre-commit hook's arguments, without --fix
        "ruff check": run([RUFF, "check", "--no-cache", "--select=F401,F821,F823,UP037", *files]),
        "isort": run([ISORT, "--check-only", "--diff", "--settings-path", str(TREE / ".isort.cfg"), *files]),
    }
    for rel in cuh:
        src = (tree / rel).read_text()
        fmt = run([str(CLANG), f"--style=file:{TREE / STYLE}", f"--assume-filename={rel}"], input=src).stdout
        checks[f"clang-format {rel.rsplit('/', 1)[1]}"] = subprocess.CompletedProcess([], int(fmt != src), "", "")
    for name, r in checks.items():
        print(f"{label:8s} {name}: {'clean' if r.returncode == 0 else 'NOT CLEAN'}")
        if r.returncode:
            print(r.stdout[-3000:], r.stderr[-2000:])
            ok &= label != "applied"
print("RESULT:", "all clean" if ok else "NOT CLEAN")
