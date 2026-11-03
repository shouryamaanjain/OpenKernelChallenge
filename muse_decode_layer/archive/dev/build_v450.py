"""v450 LVE: lean8s (verify-1 sliding attention) may trigger the o-proj launch before its PDL wait (as v449 LTS does for the
decode attention): Params.etrig from bit 4 of the host `var` argument; knob _LV_ETRIG.  usage: python dev/build_v450.py in.py out.py"""
import sys
src, out = sys.argv[1:3]
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:100])
    s = s.replace(old, new)


i0 = s.index('LV_SRC = r"""')
i1 = s.index('"""', i0 + 14)
lv = s[i0:i1]
def lrep(old, new):
    global lv
    assert lv.count(old) == 1, (lv.count(old), old[:80])
    lv = lv.replace(old, new)
lrep("float qk_scale;\nint sortn;\nint bshift;\n};", "float qk_scale;\nint sortn;\nint bshift;\nint etrig;   // v450\n};")
lrep("""vr[i] = make_uint4(0, 0, 0, 0);
}
}
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");""", """vr[i] = make_uint4(0, 0, 0, 0);
}
}
if (p.etrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // v450 LVE: early o-proj launch
asm volatile("griddepcontrol.wait;" ::: "memory");
if (!p.etrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");""")
lrep("p.qk_scale = (float)qk_scale;\n", "p.qk_scale = (float)qk_scale;\np.etrig = (int)((var >> 4) & 1);\nvar &= 15;\n")
s = s[:i0] + lv + s[i1:]
rep('_lv = load_inline("muse_layer_v338_lv"', '_lv = load_inline("muse_layer_v450_lv"')
rep('''og, B, 16, 2, cfg["sm_scale"] * cfg["qk_scale_factor"], 3)''', '''og, B, 16, 2, cfg["sm_scale"] * cfg["qk_scale_factor"], 3 | (16 if _LV_ETRIG else 0))''')
rep('_LV8 = int(os.environ.get("MUSE_LV8", "1"))\n', '_LV8 = int(os.environ.get("MUSE_LV8", "1"))\n_LV_ETRIG = int(os.environ.get("MUSE_LV_ETRIG", "0"))   # v450: lean8s triggers the o-proj before its PDL wait\n')
open(out, "w").write(s)
compile(s, out, "exec")
print(out, len(s.encode()))
