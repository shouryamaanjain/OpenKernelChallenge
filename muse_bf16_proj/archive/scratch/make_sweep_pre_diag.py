# H200 sweep probe: the v72 submission with CANDS replaced by a sweep (many candidates for a few shapes; every other
# shape falls back to torch matmuls), and the wq / rx / rd instantiation lists cut to exactly what the sweep needs (so
# the judge compile stays well under the 300 s prepare limit). Run as an okc check: the [tune] lines in the log are the
# H200 times of every candidate (first pass 45 reps, best three again with 135).
# usage: python3 scratch/make_sweep.py <spec.py>   (spec defines NAME and CANDS) -> probe/sw_<NAME>.py
import subprocess, sys, runpy
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
spec = runpy.run_path(sys.argv[1])
name, cands = spec['NAME'], spec['CANDS']
KB = {"qkv_gate": 128, "pooler": 128, "o": 16, "unpooler": 64}
wq, rx, rd = [], [], []
for (layer, m), cl in cands.items():
    for ch in cl:
        if ch[0] == "wq":    # ("wq", NT, NWG, CL, WS, XS, DP, KQ, SO[, XPF])
            _ws, _xs, _dp, _kq = ch[4], ch[5], ch[6], ch[7]
            assert not (_kq > 1 and (_ws % _kq or _xs % _kq)), f"unsafe wq config (ring % KQ: stale mbarrier parity): {ch}"
            assert not ((_dp % 20) >= 10 and (_dp % 20) // 10 + 1 == 2 and _kq == 4), f"unsafe wq config (UB2 + KQ4: wrong results): {ch}"
            t = f"X({ch[1]}, {ch[2]}, {ch[3]}, {ch[4]}, {ch[5]}, {ch[6]}, {ch[7]})"
            if t not in wq: wq.append(t)
        elif ch[0] == "rx":  # ("rx", MT, ST, WK, CS, WR)
            t = f"X({ch[1]}, {ch[2]}, {ch[3]}, {ch[4]}, {ch[5]}, {KB[layer] // (ch[4] * ch[3])})"
            if t not in rx: rx.append(t)
        elif ch[0] == "rd":  # ("rd", MT, ST, WK, CS, D9): extra instantiations beyond RD_SMALLM are harmless duplicates
            d9 = ch[5]
            kuc = KB[layer] // (ch[4] * ch[3]) if (d9 >> 5) & 1 else 0
            t = f"RDX({ch[1]}, {ch[2]}, {ch[3]}, {ch[4]}, {kuc}, {d9})"
            if t not in rd: rd.append(t)
tmpl = f'src/sw_{name}_tmpl.py'
import os
GEN = os.environ.get("GEN", "make_v72.py")   # template generator (newer ones add F11 / og / VE candidates)
subprocess.run(['python3', root + 'scratch/' + GEN, tmpl, 'scratch/v72_cands.txt'], check=True, cwd=root)
s = open(root + tmpl).read()
i = s.index('CANDS = {')
j = s.index('\n}\n', i) + 3
s = s[:i] + 'CANDS = {\n' + ''.join(f'    {k!r}: {v!r},\n' for k, v in cands.items()) + '}\n' + s[j:]
defs = '#define WQ_LIST(X) ' + (' '.join(wq) if wq else 'X(32, 1, 2, 4, 4, 2, 1)') + '\n'
defs += '#define RX_LIST(X) ' + (' '.join(rx) if rx else 'X(4, 1, 4, 1, 4, 4)') + '\n'
if rd: defs += '#define RD_XLIST ' + ' '.join(rd) + '\n'
k = s.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""')
s = s[:k] + '\n' + defs + s[k:]
# diagnostic-only candidates (rd code bit 27: escape patching off, NOT lossless) are timed but never selected
old_top = "top = sorted(range(len(ok)), key=lambda i: ts[i])[:3]"
assert s.count(old_top) == 1
s = s.replace(old_top, "top = sorted([i for i in range(len(ok)) if not (ok[i][0] == 'rd' and len(ok[i]) > 5 and (ok[i][5] >> 27) & 1)], key=lambda i: ts[i])[:3]")
# the judge's profiler floods the log after prepare and only the last 16000 chars are kept: keep every [tune] line and
# print them all again when the process exits
old_pr = 'print(f"[tune] {layer} m={b}: " + " | ".join(f"{c} {t * 1e3:.1f}" for c, t in zip(ok, ts)) + fin + f" -> {best}", flush=True)'
assert s.count(old_pr) == 1
s = s.replace(old_pr, '_TL.append(f"[tune] {layer} m={b}: " + " | ".join(f"{c} {t * 1e3:.1f}" for c, t in zip(ok, ts)) + fin + f" -> {best}"); print(_TL[-1], flush=True)')
k0 = s.index('def kernel_fn(')
s = s[:k0] + '_TL = []\nimport atexit as _ae\n_ae.register(lambda: print("\\n".join(["[TUNE-END]"] + _TL), flush=True))\n\n\n' + s[k0:]
assert s.count('load_inline("muse_proj_v56"') == 1
s = s.replace('load_inline("muse_proj_v56"', f'load_inline("muse_sw_{name}"')
for v_ in ('v72', 'v74', 'v77', 'v78'):
    s = s.replace(f'Dense projections with losslessly compressed weights ({v_})', f'Sweep probe {name} ({v_} base)')
open(root + tmpl, 'w').write(s)
subprocess.run(['python3', root + 'src/mk2.py', tmpl, f'probe/sw_{name}.py'], check=True, cwd=root)
print(f"probe/sw_{name}.py: {sum(len(v) for v in cands.values())} candidates on {len(cands)} shapes; wq {len(wq)}, rx {len(rx)}, rd {len(rd)} instantiations")
