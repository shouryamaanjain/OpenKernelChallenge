import sys, torch
sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_decode_layer")
from run import load_module
L = load_module(sys.argv[1], "lay")
for B, Lq, win in ((16, 1, 2048), (32, 1, 2048), (16, 1, 0), (32, 1, 0), (1, 1, 0)):
    plan = L._A7__plan7(B, 1, Lq, win, 86001, 1, "cuda")
    tuned = L._A7__TUNED7.get((B, Lq, bool(win), 1))
    print(B, Lq, win, "plan", plan, "tuned", tuned)
