"""v221 = v220 + a smaller moe8 fixed build: with -DM8_PWC (on top of M8_FIXED) the v252 pre-warm path is a compile-time
constant (the fixed build serves only the plain T <= 8 call, where pw = p.T <= 8 && ... is always true), so the whole
non-pre-warm copy of every role's loop and the 9-32-token table branch drop out: moe8_kernel 5,864 -> 2,408 SASS
instructions (the moe session's v134c: instruction footprint is a first-order cost on the H200).
Knob _M8FIXV: 1 = the v219 fixed build (M8_FIXED), 2 = M8_FIXED + M8_PWC (default).
usage: python build_v221.py sub_v220.py sub_v221.py"""
import re, sys

SRC, OUT = sys.argv[1:3]
s = open(SRC).read()


def rep(src, old, new, cnt=1):
    assert src.count(old) == cnt, (old[:70], src.count(old))
    return src.replace(old, new)


old = "  const bool pw = p.prew2 && p.T <= MAXT && p.pp == nullptr && p.amax == 0 && p.dynpct == 0;   // v252 pre-warm path\n"
s = rep(s, old, "#if defined(M8_FIXED) && defined(M8_PWC)\n"
        "  constexpr bool pw = true;   // this build serves the plain T <= 8 call only: the pre-warm path, nothing else\n#else\n"
        + old + "#endif\n")
old = "  } else if (warp == 0) {   // up to 32 tokens: experts with more than 8 tokens run as chunks of 8\n"
i = s.index(old)
j = s.index("  __syncthreads();\n  M8T(2);", i)
s = s[:i] + "#if !(defined(M8_FIXED) && defined(M8_PWC))\n" + s[i:j] + "#else\n  }\n#endif\n" + s[j:]

# the fixed build by version: 1 = M8_FIXED (v219), 2 = M8_FIXED + M8_PWC
m = re.search(r"def _moe8_mod\(fixed=False\):\n(?:    .*\n)+", s)
body = m.group(0)
assert '(["-DM8_FIXED"] if fixed else [])' in body, body
nb = body.replace('(["-DM8_FIXED"] if fixed else [])', '(["-DM8_FIXED"] if fixed else []) + (["-DM8_PWC"] if fixed == 2 else [])')
nb = nb.replace('("f" if fixed else "")', '(("f" if fixed == 1 else "f2") if fixed else "")')
assert nb != body and '"f2"' in nb, nb
s = s.replace(body, nb)
s = rep(s, "m8 = _moe8_mod(_m8_fixed_ok())", "m8 = _moe8_mod(_M8FIXV if _m8_fixed_ok() else False)")
s = rep(s, "((_moe8_mod, (lambda: _moe8_mod(True))) if _MOE8 else ())", "((_moe8_mod, (lambda: _moe8_mod(_M8FIXV))) if _MOE8 else ())")
old = "_MOEWMIX = 0 "
s = rep(s, old, "_M8FIXV = 2   # moe8 fixed build: 1 M8_FIXED (v219), 2 + M8_PWC (pre-warm path compile-time, 2,408 instr)\n" + old)
s = re.sub(r'"muse_layer_v220', '"muse_layer_v221', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
