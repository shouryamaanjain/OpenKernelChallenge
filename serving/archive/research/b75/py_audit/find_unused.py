"""List names defined on added lines (top-level defs/classes/assignments, methods,
attributes set via self.X =, function parameters) and count their word-boundary
references across the snap-X13 python tree. Read-only."""

import ast
import os
import re
import subprocess
import sys

SNAP = "/home/ubuntu/okc-work/serving/snap-X13/python"
ADDED = "/home/ubuntu/okc-work/serving/research/b75/py_audit/added"


def added_lines(fname):
    lines = set()
    with open(os.path.join(ADDED, fname)) as f:
        for row in f:
            num = row.split("\t", 1)[0]
            if num.isdigit():
                lines.add(int(num))
    return lines


def count_refs(name):
    out = subprocess.run(
        ["grep", "-rnw", "--include=*.py", name, SNAP],
        capture_output=True,
        text=True,
    ).stdout
    return [l for l in out.splitlines() if l]


def main():
    for fname in sorted(os.listdir(ADDED)):
        src_rel = fname[: -len(".txt")].replace("__", "/")
        # python/sglang/... -> restore dunder files
        src_rel = src_rel.replace("//init/", "/__init__")
        path = os.path.join("/home/ubuntu/okc-work/serving/snap-X13", src_rel)
        if not os.path.exists(path):
            path = path.replace("/init.py", "/__init__.py")
        if not os.path.exists(path):
            print("MISSING", fname, path)
            continue
        added = added_lines(fname)
        tree = ast.parse(open(path).read())
        print(f"=== {path}")
        for node in ast.walk(tree):
            names = []
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.lineno in added:
                    names.append(("def", node.name))
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for a in node.args.args + node.args.kwonlyargs:
                        if a.lineno in added and a.arg not in ("self", "cls"):
                            # parameter: count uses inside the function body
                            body_src = ast.get_source_segment(open(path).read(), node)
                            uses = len(re.findall(r"\b%s\b" % re.escape(a.arg), body_src))
                            if uses <= 1:
                                print(f"  PARAM-UNUSED? {node.name}({a.arg}) line {a.lineno} uses={uses}")
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                if node.lineno in added:
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    for t in targets:
                        if isinstance(t, ast.Name):
                            names.append(("var", t.id))
                        elif isinstance(t, ast.Attribute):
                            names.append(("attr", t.attr))
            for kind, name in names:
                refs = count_refs(name)
                if len(refs) <= 2:
                    print(f"  {kind} {name} refs={len(refs)}")
                    for r in refs:
                        print("     ", r[len(SNAP) + 1 :][:160])


if __name__ == "__main__":
    main()
