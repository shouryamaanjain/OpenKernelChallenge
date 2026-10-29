# H200 global-queue probe: out = src with dev/mb/qprobe.py (QP_SRC / qp_main) run at the end of prepare() ('QP' lines:
# stream TB/s, flag latency, dependent-load latency, grid-barrier cost vs TMA bytes in flight per SM; 130 or 66 SMs).
# usage: python make_qprobe.py src.py out.py
import os
import sys

SRC, OUT = sys.argv[1:3]
s = open(SRC).read()
q = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mb", "qprobe.py")).read()
i, j = q.index("QP_SRC = r"), q.index('\n\nif __name__ == "__main__":')
body = q[i:j].replace('def qp_main(log=print, name="qprobe_mb"):', 'def qp_main(log=print, name="muse_qprobe_h200"):')
anchor = "\n\ndef _lt_tune(st, dev):"
assert s.count(anchor) == 1
s = s.replace(anchor, "\n\n" + body + anchor)
old = "    _lt_tune(st, dev)\n    return st\n"
assert s.count(old) == 1
s = s.replace(old, "    _lt_tune(st, dev)\n    try:\n        qp_main(log=lambda m: print(m, flush=True))\n"
                   "    except Exception as _e:\n        print('QP failed:', repr(_e), flush=True)\n    return st\n")
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
