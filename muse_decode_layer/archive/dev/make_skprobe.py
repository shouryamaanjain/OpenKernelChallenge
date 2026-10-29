# H200 no-bubble skeleton probe: out = src with dev/mk/skel.py run at the end of prepare() ('SK' lines).
# usage: python make_skprobe.py src.py out.py
import os
import sys

SRC, OUT = sys.argv[1:3]
s = open(SRC).read()
q = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mk", "skel.py")).read()
i, j = q.index('SRC = r"""'), q.index('\n\nif __name__ == "__main__":')
body = q[i:j].replace('SRC = r"""', 'SK_SRC = r"""', 1).replace("CPP = (", "SK_CPP = (", 1)
body = body.replace("load_inline(name, cpp_sources=CPP, cuda_sources=SRC,", "load_inline(name, cpp_sources=SK_CPP, cuda_sources=SK_SRC,")
body = body.replace('def skel_main(log=print, name="mk_skel",', 'def skel_main(log=print, name="muse_skel_h200",')
assert "SK_SRC" in body and "SK_CPP" in body
anchor = "\n\ndef _lt_tune(st, dev):"
assert s.count(anchor) == 1
s = s.replace(anchor, "\n\n" + body + anchor)
old = "    _lt_tune(st, dev)\n    return st\n"
assert s.count(old) == 1
s = s.replace(old, "    _lt_tune(st, dev)\n    try:\n        skel_main(log=lambda m: print(m, flush=True), spins=(0, 80), caps=(3, 4, 0), modes=(0,),\n"
                   "                  shapes=((\"d1\", None), (\"v1\", PH_MB_V1)))\n"
                   "    except Exception as _e:\n        import traceback\n        print('SK failed:', repr(_e), traceback.format_exc()[-1500:], flush=True)\n    return st\n")
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
