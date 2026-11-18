#!/usr/bin/env python3
"""PL9q11e = PL9q11d + audit N1 (research/b90/AUDIT-PL9q12-final.md): the help text of --layernorm-sp-lend-experts states
the by-expert BF16 threshold, now 4,096 rows (change 2).   q11e_edit.py TREE"""
import sys

OLD = '"rank whose partial sum it joins changes. From 8,192 tokens, BF16 expert layers "'
NEW = '"rank whose partial sum it joins changes. From 4,096 tokens, BF16 expert layers "'


def apply(text):
    assert text.count(OLD) == 1, "expected the help sentence once"
    return text.replace(OLD, NEW)


if __name__ == "__main__":
    path = f"{sys.argv[1].rstrip('/')}/python/sglang/srt/arg_groups/fields/parallel.py"
    fixed = apply(open(path).read())
    open(path, "w").write(fixed)
    print("PL9q11e help text applied")
