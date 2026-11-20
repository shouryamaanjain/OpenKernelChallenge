#!/usr/bin/env python3
"""Compares the small helper functions a patch adds with those of reference source trees (third-party clones).

    python3 third_party_compare.py PATCH.diff REF_DIR [REF_DIR ...]

For every small function defined in the patch's added lines (a definition of at most 40 lines that starts with a
CUDA / inline qualifier), reports whether a function of the same name exists in a reference tree and whether its
definition is identical after whitespace is normalised. Used for the third-party section of the serving README:
the reference trees were the two public repositories of other participants that we had cloned and the two MIT
repositories named there (none of them is part of this export).
"""
import os, re, sys

norm = lambda s: re.sub(r"\s+", " ", s).strip()


def helpers(text):
    out, lines, i = {}, text.split("\n"), 0
    while i < len(lines):
        m = re.match(r"\s*(?:static\s+)?(?:__device__|SGL_DEVICE|inline|__forceinline__|__host__)[\w\s\*&:<>,]*?\b(\w+)\s*\(", lines[i])
        if m and not lines[i].rstrip().endswith(";"):
            j, body = i, []
            while j < len(lines) and j < i + 40:
                body.append(lines[j])
                if lines[j].rstrip() == "}" or (lines[j].rstrip().endswith("}") and j == i):
                    break
                j += 1
            if j < len(lines) and j < i + 40:
                out.setdefault(m.group(1), norm("\n".join(body)))
            i = j + 1
        else:
            i += 1
    return out


def main():
    patch = open(sys.argv[1], errors="replace").read()
    added = "\n".join(ln[1:] for ln in patch.split("\n") if ln.startswith("+") and not ln.startswith("+++"))
    ours, ref = helpers(added), {}
    for top in sys.argv[2:]:
        for root, dirs, files in os.walk(top):
            dirs[:] = [d for d in dirs if d != ".git"]
            for f in files:
                p = os.path.join(root, f)
                try:
                    t = open(p, errors="replace").read()
                except OSError:
                    continue
                if "\0" in t[:4000]:
                    continue
                for k, v in helpers(t).items():
                    ref.setdefault(k, {})[v] = os.path.relpath(p, top)
    same = sorted((k, ref[k][v], len(v)) for k, v in ours.items() if k in ref and v in ref[k])
    named = sorted((k, list(ref[k].values())[0]) for k, v in ours.items() if k in ref and v not in ref[k])
    print(f"small helper definitions in the patch's added lines: {len(ours)} ({len(added)} added characters)")
    print(f"identical definition in a reference file: {len(same)} ({sum(n for _, _, n in same)} characters)")
    for k, src, n in same:
        print(f"    {k:28s} {n:4d} chars  {src}")
    print(f"same name, different body: {len(named)}")
    for k, src in named:
        print(f"    {k:28s} {src}")


if __name__ == "__main__":
    main()
