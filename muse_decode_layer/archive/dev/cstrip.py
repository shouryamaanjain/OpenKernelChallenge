"""C/C++ source stripper: removes // and /* */ comments outside string / char literals, per-line leading /
trailing whitespace and empty lines (the code is unchanged)."""


def strip_c(src):
    out, i, n = [], 0, len(src)
    res = []
    in_str = in_chr = False
    while i < n:
        c = src[i]
        if in_str:
            res.append(c)
            if c == "\\":
                res.append(src[i + 1]); i += 2; continue
            if c == '"':
                in_str = False
            i += 1; continue
        if in_chr:
            res.append(c)
            if c == "\\":
                res.append(src[i + 1]); i += 2; continue
            if c == "'":
                in_chr = False
            i += 1; continue
        if src.startswith("//", i):
            j = src.find("\n", i)
            i = n if j < 0 else j
            continue
        if src.startswith("/*", i):
            j = src.find("*/", i + 2)
            assert j >= 0
            i = j + 2
            res.append(" ")
            continue
        if c == '"':
            in_str = True
        elif c == "'" and not (i > 0 and (src[i - 1].isalnum())):   # skip digit separators like 1'000 (none expected)
            in_chr = True
        res.append(c)
        i += 1
    t = "".join(res)
    ls = [l.strip() for l in t.split("\n")]
    # keep a continued macro line's trailing backslash; drop blank lines
    return "\n".join(l for l in ls if l) + "\n"


