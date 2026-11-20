import sys, json, torch
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
from run import load_module, gen, capture, flush_l2
ref = load_module("/work/muse_decode_layer/reference.py", "reference")
sub = load_module("/work/muse_decode_layer/dev/sub_v8_tl.py", "sub")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
st = sub.prepare(w)
ext = sub._load()
cases = json.load(open("/work/muse_decode_layer/cases.json"))["benchmarks"]
idx = int(sys.argv[1])
c = cases[idx]
d = gen(ref, c, w, seed=c["seed"])
g, _ = capture(lambda dd: sub.kernel_fn(dd, st), d)
names = ["?"] * 0
for rep in range(3):
    ext.read_tl()
    flush_l2(); torch.cuda.synchronize()
    g.replay(); torch.cuda.synchronize()
    tl = ext.read_tl()
n = int(tl[-1]); t = tl[:-1].view(128, 3)[:n].tolist()
t0 = t[0][0]
print(c)
prev = None
for i, (a, b, _) in enumerate(t):
    print(f"k{i:2d} launch {(a - t0) / 1e3:7.2f} us   after-wait {(b - t0) / 1e3:7.2f} us   (+{(b - prev) / 1e3 if prev else 0:6.2f})")
    prev = b

c = ext.read_cta().view(132, 3).tolist()
st_ = sorted(x[1] - t0 for x in c); en = sorted(x[2] - t0 for x in c); la = sorted(x[0] - t0 for x in c)
q = lambda v, f: v[int(f * (len(v) - 1))] / 1e3
print(f"pooler CTAs: launch min {q(la,0):.1f} med {q(la,.5):.1f} max {q(la,1):.1f} | mainloop start min {q(st_,0):.1f} med {q(st_,.5):.1f} max {q(st_,1):.1f} | end min {q(en,0):.1f} med {q(en,.5):.1f} max {q(en,1):.1f}")
order = sorted(range(132), key=lambda i: -(c[i][2] - c[i][1]))
print("slowest CTAs (id, mainloop us):", [(i, round((c[i][2] - c[i][1]) / 1e3, 1)) for i in order[:8]], "fastest:", [(i, round((c[i][2] - c[i][1]) / 1e3, 1)) for i in order[-3:]])
