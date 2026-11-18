#!/usr/bin/env python3
"""The second-pass Python trims of trim_docs_C.py (run after trim_docs_C1.py), less entry 63: the final PL9q11c base
(b98) condensed that docstring (muse_spark.py, BF16 experts over an SP pass) itself. Same checks as trim_docs_C.py.
    trim_docs_C2.py TREE [--check REFERENCE_TREE]"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("trim_docs_C", os.path.join(HERE, "trim_docs_C.py"))
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)
SKIP = {63}
TRIMS = [t for i, t in enumerate(C.TRIMS) if i not in SKIP]


def main():
    tree = sys.argv[1].rstrip("/")
    saved = 0
    for rel, old, new in TRIMS:
        path = f"{tree}/{rel}"
        text = open(path).read()
        if text.count(new) == 1 and old not in text:
            continue
        assert text.count(old) == 1, (rel, old[:50], text.count(old))
        assert all(len(x) <= 92 for x in new.split("\n") if x not in old), (rel, new[:50])
        open(path, "w").write(text.replace(old, new))
        saved += len(old) - len(new)
    print(f"saved {saved} B")
    if "--check" in sys.argv:
        ref = sys.argv[sys.argv.index("--check") + 1].rstrip("/")
        for rel in sorted({t[0] for t in TRIMS}):
            print(rel, "code unchanged:", C.code(f"{tree}/{rel}") == C.code(f"{ref}/{rel}"))


if __name__ == "__main__":
    main()
