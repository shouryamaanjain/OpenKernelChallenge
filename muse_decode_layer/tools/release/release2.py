"""Release build v2: like dev/release.py, plus every raw C++ source string (NAME_SRC = r\"\"\"...\"\"\") gets its comments
(// and /* */ outside string / char literals) and its per-line leading / trailing whitespace removed, and empty lines
dropped. Same code, fewer bytes. Checks the result parses and is < 1,000,000 bytes.
usage: python dev/release2.py dev_layer.py out.py"""
import ast, io, re, sys, tokenize

sys.path.insert(0, __import__("os").path.dirname(__file__))
from cstrip import strip_c   # noqa: E402


def strip_sources(s):
    out, pos = [], 0
    for m in re.finditer(r'^([A-Z0-9_]+_SRC) = r(""")', s, re.M):
        a = m.end()
        b = s.index('"""', a)
        if a < pos:
            continue
        body = s[a:b]
        lead = "" if body.startswith("\n") else ""
        out.append(s[pos:a])
        out.append("\n" + strip_c(body))
        pos = b
    out.append(s[pos:])
    return "".join(out)


if __name__ == "__main__":
    src = open(sys.argv[1]).read()
    assert src.startswith("# okc: problem=muse_decode_layer"), "first line must be the okc problem tag"
    s1 = strip_sources(src)
    # embedded code's license / attribution blocks stay verbatim: every comment block around an "EXTERNAL" banner
    s1l = s1.split("\n")
    keep = set()
    for i, l in enumerate(s1l):
        if l.lstrip().startswith("#") and "EXTERNAL" in l:
            a = i
            while a > 0 and s1l[a - 1].lstrip().startswith("#"):
                a -= 1
            b = i
            while b + 1 < len(s1l) and s1l[b + 1].lstrip().startswith("#"):
                b += 1
            keep.update(range(a + 1, b + 2))
    drop = {t.start[0] for t in tokenize.generate_tokens(io.StringIO(s1).readline)
            if t.start[0] not in keep
            if t.type == tokenize.COMMENT and t.line.strip().startswith("#") and t.start[0] > 1
            and not t.line.strip().startswith("# Portions") and "Apache" not in t.line and "Copyright" not in t.line
            and "alygg77" not in t.line and "vjeux" not in t.line and "matvey" not in t.line and "notice" not in t.line.lower()}
    out = "\n".join(l for i, l in enumerate(s1.split("\n"), 1) if i not in drop)
    ast.parse(out)
    n = len(out.encode())
    assert n < 1_000_000, f"{n} bytes"
    open(sys.argv[2], "w").write(out)
    print(sys.argv[2], n, "bytes (from", len(src.encode()), ")")
