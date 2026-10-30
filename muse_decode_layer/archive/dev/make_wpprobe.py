# H200 W-path probe: out = src with dev/wp/wpbench.py's wp_main run at the end of prepare() ('WP' lines: us per 576 KB
# unit and TB/s for the lockstep vs ping-pong consumer schedules, N 16/32/48/64, 132 and 92 CTAs; mode 1 = pure stream).
# usage: python make_wpprobe.py src.py out.py
import os
import sys

SRC, OUT = sys.argv[1:3]
s = open(SRC).read()
q = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "wp", "wpbench.py")).read()
i, j = q.index("NS_LIST = ("), q.index('\n\nif __name__ == "__main__":')
body = q[i:j]
anchor = "\n\ndef _lt_tune(st, dev):"
assert s.count(anchor) == 1
s = s.replace(anchor, "\n\n" + body + anchor)
old = "    _lt_tune(st, dev)\n    return st\n"
assert s.count(old) == 1
inst = "[(16, 0, 4, 4, 1), (16, 0, 4, 4, 0), (16, 0, 4, 4, 3), (16, 0, 4, 4, 4), (32, 0, 4, 4, 0), (32, 0, 4, 4, 4), (48, 0, 4, 2, 0), (48, 0, 4, 2, 4), (64, 0, 4, 2, 0), (64, 0, 4, 2, 4), (16, 1, 4, 2, 0), (32, 1, 4, 1, 0)]"
s = s.replace(old, "    _lt_tune(st, dev)\n    try:\n"
                   "        wp_main(log=lambda m: print(m, flush=True), name='muse_wp_h200', gs=(132, 92), upl=6, reps=3, inst=" + inst + ", lock=False)\n"
                   "    except Exception as _e:\n        print('WP failed:', repr(_e), flush=True)\n    return st\n")
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
