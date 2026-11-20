"""Drop the cuBLASLt search helpers lts_enum / lts_expand (C++), only used by the stripped _lt_search_cands.
Function bodies are removed by brace matching (release-stripped sources put inner braces at column 0).
usage: python3 dev/strip_lts_cpp.py IN OUT"""
import sys

src, out = sys.argv[1], sys.argv[2]
s = open(src).read()


def cut_function(s, head):
    a = s.index(head)
    i = s.index("{", a)
    depth = 0
    k = i
    while True:
        c = s[k]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                break
        k += 1
    end = k + 1
    if s[end:end + 1] == "\n":
        end += 1
    return s[:a] + s[end:]


for name in ("lts_enum", "lts_expand"):
    head = "torch::Tensor %s(int64_t m" % name
    # the definition is the first occurrence (it has a body); the declaration (ending in ';') comes later in CPP_SRC
    d0 = s.index(head)
    semi = s.index(";", d0); brace = s.index("{", d0)
    assert brace < semi, name + ": first occurrence is not the definition"
    s = cut_function(s, head)
    i = s.index(head)
    j = s.index(";\n", i) + 2
    assert "{" not in s[i:j], name + ": second occurrence is not a declaration"
    s = s[:i] + s[j:]
    assert s.count('"%s", ' % name) == 1, name
    s = s.replace('"%s", ' % name, "")
assert "lts_enum" not in s and "lts_expand" not in s
compile(s, out, "exec")
open(out, "w").write(s)
print("wrote", out, len(s.encode()))
