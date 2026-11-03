"""H200 in-job per-SM stream-rate probe: appends dev/smr/smrate.py's kernel + analysis to a layer file, run at the end of
prepare() (prints SMR lines). usage: python dev/smr/mk_smr_probe.py base.py out.py"""
import sys, re
base, out = sys.argv[1:3]
s = open(base).read()
src = open("/home/ubuntu/okc-work/muse_decode_layer/dev/smr/smrate.py").read()
cu = src[src.index("src = r'''") + len("src = r'''"):src.index("'''", src.index("src = r'''") + 12)]
probe = '''

_SMR_CU = r\'\'\'''' + cu + '''\'\'\'


def _smr_probe():
    import statistics, math, time as _t
    t0 = _t.time()
    from torch.utils.cpp_extension import load_inline as _li
    m = _li("smr_probe_v1", cpp_sources="void run(torch::Tensor w, torch::Tensor cum, int64_t mode, int64_t grid, torch::Tensor rec);",
            cuda_sources=_SMR_CU, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    dev = "cuda"
    NU = 4608
    w = torch.randint(0, 255, (NU * 13312,), dtype=torch.uint8, device=dev)
    flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    fsum = torch.zeros((), dtype=torch.float32, device=dev)
    rec = torch.zeros((132, 5), dtype=torch.int64, device=dev)
    cum0 = torch.zeros(133, dtype=torch.int32, device=dev)
    def once(cum, mode):
        fsum.copy_(flush.sum()); torch.cuda.synchronize()
        m.run(w, cum, mode, 132, rec); torch.cuda.synchronize()
        r = rec.cpu().tolist()
        tb = min(x[1] for x in r)
        return {int(x[0]): ((x[3] - tb) / 1e3, (x[3] - x[2]) / 1e3, int(x[4])) for x in r}
    for _ in range(3): once(cum0, 0)
    R = 60
    runs = [once(cum0, 0) for _ in range(R)]
    sms = sorted(runs[0])
    h = R // 2
    ra = {s_: statistics.mean(r[s_][2] / r[s_][1] for r in runs[:h]) for s_ in sms}
    rb = {s_: statistics.mean(r[s_][2] / r[s_][1] for r in runs[h:]) for s_ in sms}
    xa = [ra[s_] for s_ in sms]; xb = [rb[s_] for s_ in sms]
    ma, mb = statistics.mean(xa), statistics.mean(xb)
    corr = sum((a - ma) * (b - mb) for a, b in zip(xa, xb)) / math.sqrt(sum((a - ma) ** 2 for a in xa) * sum((b - mb) ** 2 for b in xb))
    ends = [max(r[s_][0] for s_ in sms) for r in runs]
    mends = [statistics.mean(r[s_][0] for s_ in sms) for r in runs]
    print(f"SMR equal split: end median {statistics.median(ends):.2f} us, mean-CTA end {statistics.median(mends):.2f}; rate min {min(xa):.3f} max "
          f"{max(xa):.3f} mean {ma:.3f} units/us cv {statistics.pstdev(xa) / ma * 100:.1f}%; half-vs-half corr {corr:.3f}; nsm {len(sms)}", flush=True)
    rall = {s_: statistics.mean(r[s_][2] / r[s_][1] for r in runs) for s_ in sms}
    tot = sum(rall.values()); cumv = [0] * 133; acc = 0.0
    for i in range(132):
        acc += (rall.get(i, ma) / tot) * NU
        cumv[i + 1] = int(round(acc))
    cumv[132] = NU
    cum1 = torch.tensor(cumv, dtype=torch.int32, device=dev)
    for _ in range(3): once(cum1, 1)
    e_a, e_b = [], []
    for i in range(R):
        e_a.append(max(v[0] for v in once(cum0, 0).values())); e_b.append(max(v[0] for v in once(cum1, 1).values()))
    print(f"SMR interleaved: equal {statistics.median(e_a):.2f} / weighted {statistics.median(e_b):.2f} us (p90 {sorted(e_a)[int(.9*R)]:.2f} / {sorted(e_b)[int(.9*R)]:.2f})", flush=True)
    print("SMR rate by smid: " + " ".join(f"{s_}:{rall[s_]:.3f}" for s_ in sms), flush=True)
    print(f"SMR done ({_t.time() - t0:.0f} s)", flush=True)
'''
old = '    print(f"prepare done in {_tp.time() - _tp0:.1f} s", flush=True)\n    return st\n'
assert s.count(old) == 1
s = s.replace(old, '    try:\n        _smr_probe()\n    except Exception as e_:\n        print("SMR failed", e_, flush=True)\n' + old)
s = s + probe
open(out, "w").write(s)
print(out, len(s.encode()))
