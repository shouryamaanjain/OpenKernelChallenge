"""Probe base for K2 (sk2) A/B: a knob-set release file -> the same with lean8s and moe8 dropped (size; T = 1 and v1 are not
timed by the K2 probe; T = 1 runs on the sibling MoE kernel). usage: python dev/k2probe_base.py IN OUT"""
import re, sys
s = open(sys.argv[1]).read()
for name in ("LV_SRC", "MOE8_SRC"):
    i = s.index(name + ' = r"""'); j = s.index('"""', i + len(name) + 6)
    s = s[:i] + name + ' = r"""' + s[j:]
old = "for f in (_load, _attn_mod, _A7__att7, _lv_mod, _moe_mod,"
assert s.count(old) == 1
s = s.replace(old, "for f in (_load, _attn_mod, _A7__att7, _moe_mod,")
s, n = re.subn(r'^_LV8 = int\(os\.environ\.get\("MUSE_LV8", "1"\)\)', '_LV8 = 0', s, flags=re.M)
assert n == 1
s, n = re.subn(r'^_MOE8 = 1\b', '_MOE8 = 0', s, flags=re.M)
assert n == 1
open(sys.argv[2], "w").write(s)
compile(s, sys.argv[2], "exec")
print(sys.argv[2], len(s.encode()))
