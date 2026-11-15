"""Strip the ALIAS_SLOTS blocks (keep #else parts) from the draft and compare with snap-V1: the non-alias builds must
see exactly today's source. Usage: python unifdef_check.py A_FILE B_FILE"""
import sys


def strip(lines):
    out, state, depth = [], None, 0
    for line in lines:
        t = line.strip()
        if state is None:
            if t == "#ifdef ALIAS_SLOTS":
                state, depth = "alias", 0
                continue
            out.append(line)
            continue
        if t.startswith("#if"):
            depth += 1
        elif t == "#endif":
            if depth == 0:
                state = None
                continue
            depth -= 1
        elif t == "#else" and depth == 0:
            state = "else"
            continue
        if state == "else":
            out.append(line)
    return out


def code(lines):
    # blank and comment-only lines carry no code
    return [l for l in lines if l.strip() and not l.strip().startswith("//")]


a = code(open(sys.argv[1]).read().splitlines())
b = code(strip(open(sys.argv[2]).read().splitlines()))
print(sys.argv[2].split("/")[-1], "identical code without ALIAS_SLOTS (blank / comment-only lines ignored)" if a == b else "DIFFERS")
if a != b:
    import difflib
    print("\n".join(list(difflib.unified_diff(a, b, lineterm=""))[:40]))
