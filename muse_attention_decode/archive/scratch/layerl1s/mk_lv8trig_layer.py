# Layer patch: lean8s (v1 s) triggers its PDL dependents (the o-proj and its pre-wait W prefetch) BEFORE griddepcontrol.wait,
# right after its K/V register loads are issued -- like the layer's own sliding L = 1 attention (ltrig 1) -- instead of after
# the wait. Template bit VAR & 256 (instance 259 = 3 | 256); knob MUSE_LV8_VAR=259 (default stays 3 = today's path).
# usage: python3 mk_lv8trig_layer.py <in.py> <out.py>
import sys
s = open(sys.argv[1]).read()
n0 = len(s)


def rep(old, new, count=1):
    global s
    n = s.count(old)
    assert n == count, (n, old[:120])
    s = s.replace(old, new)


lv0 = s.index('LV_SRC = r"""')
lv1 = s.index('"""', lv0 + 14)
lv = s[lv0:lv1]
old = ('asm volatile("griddepcontrol.wait;" ::: "memory");\n'
       'asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n')
assert lv.count(old) == 1, lv.count(old)
lv = lv.replace(old, 'if constexpr ((VAR & 256) != 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n'
                     'asm volatile("griddepcontrol.wait;" ::: "memory");\n'
                     'if constexpr ((VAR & 256) == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n')
oldk = "auto kern = var == 67 ? lv::lean8s_kernel<67> : var == 3 ? lv::lean8s_kernel<3>"
assert lv.count(oldk) == 1
lv = lv.replace(oldk, "auto kern = var == 259 ? lv::lean8s_kernel<259> : var == 67 ? lv::lean8s_kernel<67> : var == 3 ? lv::lean8s_kernel<3>")
s = s[:lv0] + lv + s[lv1:]
s = s.replace('"muse_layer_v338_lv_fxs"', '"muse_layer_v338_lv_trig"', 1)
open(sys.argv[2], "w").write(s)
print("wrote", sys.argv[2], len(s), "bytes (delta", len(s) - n0, ")")
