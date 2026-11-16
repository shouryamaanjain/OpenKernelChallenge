"""apply_items.py ITEMS DIR [--format]: apply dead-code items (letters a-g, comma-separated, any subset) to the CUDA
files in DIR, in place. DIR holds either the six .cuh files plus muse_spark_verify_attention.py flat (a scratch copy),
or is a repo root (python/sglang/...). Each edit is an exact string replacement that must match its expected count,
optionally inside a region [start marker, end marker). With --format, clang-format (style file found from DIR) runs on
the touched .cuh files afterwards."""
import json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = {"muse_spark_verify_attention.py": "python/sglang/kernels/ops/attention/muse_spark_verify_attention.py"}
def path(d, f):
    flat = os.path.join(d, f)
    if os.path.exists(flat):
        return flat
    return os.path.join(d, REPO.get(f, "python/sglang/kernels/jit/csrc/muse_spark/" + f))
def apply(items, d):
    touched = set()
    for it in items:
        for e in json.load(open(os.path.join(HERE, f"edits_{it}.json"))):
            p = path(d, e["file"]); s = open(p).read()
            if "region" in e:
                a = s.index(e["region"][0]); b = s.index(e["region"][1], a)
                pre, reg, post = s[:a], s[a:b], s[b:]
            else:
                pre, reg, post = "", s, ""
            n = reg.count(e["old"])
            if n != e.get("count", 1):
                raise SystemExit(f"item {it}: {e['file']}: expected {e.get('count', 1)} match(es), found {n}: {e['old'][:70]!r}")
            open(p, "w").write(pre + reg.replace(e["old"], e["new"]) + post)
            touched.add(p)
    return touched
if __name__ == "__main__":
    items = [x for x in sys.argv[1].split(",") if x]
    touched = apply(sorted(items), sys.argv[2])
    if "--format" in sys.argv:
        for p in sorted(touched):
            if p.endswith(".cuh"):
                subprocess.run([os.environ.get("CLANG_FORMAT", "clang-format"), "--style=file", "-i", p], check=True)
    print("applied", ",".join(sorted(items)), "to", len(touched), "files")
