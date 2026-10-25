# probe26 (check run): register-direct rd config sweep on the judge GPU for every m <= 32 shape (no autotune of our
# kernels: kernel_fn falls back to cuBLAS / hi+lo router). Prints, per shape, every config's graph time and cuBLAS.
import subprocess
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
subprocess.run(['python3', root + 'src/mk.py', 'src/sub39_tmpl.py', 'probe/_p26base.py'], check=True, cwd=root)
s = open(root + 'probe/_p26base.py').read()
s = s.replace('load_inline("muse_proj_v39"', 'load_inline("muse_probe26"')
rd_src = open(root + 'src/rd.cu').read()
probe = r'''

RD_CUDA = r"""@@RD@@"""

def _probe26(dev, weights):
    import time, statistics
    t_start = time.time()
    ext = load_inline("rd_probe26", cpp_sources="void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9);",
                      cuda_sources=RD_CUDA, functions=["rd_run"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DRD_MORE"], verbose=False)
    print("P26 GPU", torch.cuda.get_device_name(dev), f"compiled {time.time() - t_start:.0f}s", flush=True)
    FL = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    def tg(gs, reps=11):
        ev = [[] for _ in gs]
        for r in range(reps):
            for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
                FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
        torch.cuda.synchronize()
        return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
    z = torch.zeros(1, device=dev); gfix = _graph(lambda: z.add_(1))
    # (MT, ST, WK, CS, D9): every config with the D9 decode, the first three also with the standard one
    def _d(lst): return [c + (1,) for c in lst] + [c + (0,) for c in lst[:3]]
    C1 = _d([(1, 2, 8, 1), (1, 2, 4, 2), (1, 2, 4, 4), (1, 3, 8, 1), (1, 2, 16, 1), (1, 2, 8, 2), (1, 3, 4, 1), (1, 2, 4, 1), (1, 3, 4, 4)])
    C2 = _d([(2, 1, 8, 1), (2, 2, 8, 1), (2, 2, 4, 1), (2, 2, 4, 2), (2, 3, 4, 2), (2, 2, 2, 4), (2, 2, 16, 1), (2, 3, 4, 1)])
    C4 = _d([(4, 1, 8, 1), (4, 1, 4, 1), (4, 1, 4, 2), (4, 1, 2, 4), (4, 1, 8, 2), (4, 1, 16, 1), (4, 2, 4, 1)])
    def units_d9(units):
        u = units.clone(); shp = u.shape; v = u.view(-1, 1536)
        c = v[:, 1024:].contiguous().view(-1, 4).to(torch.int32)
        e0, s0, e8, s8 = c & 7, (c >> 3) & 1, (c >> 4) & 7, (c >> 7) & 1
        n_ = e0 | (torch.roll(s8, shifts=1, dims=1) << 3) | (e8 << 4) | (s0 << 7)
        v[:, 1024:] = n_.to(torch.uint8).view(-1, 512)
        return u.view(shp)
    keep = []
    comp_cache, ust_cache = {}, {}
    for layer in ("pooler", "qkv_gate", "unpooler", "o"):
        for m, cfgs in ((1, C1), (8, C1), (16, C2), (32, C4)):
            if time.time() - t_start > 230:
                print("P26 budget exhausted", layer, m, flush=True); break
            w = weights[layer]
            if layer == "unpooler" and m <= 8: w = w[:1024]
            w = w.contiguous(); n, k = w.shape
            if (layer, n) not in comp_cache: comp_cache[(layer, n)] = compress_bf16(w)
            comp = comp_cache[(layer, n)]
            S, KB = n // 16, comp["KB"]
            rows, cols, hb, lb = comp["rows"].cpu(), comp["cols"].cpu(), comp["hb"].cpu(), comp["lb"].cpu()
            x = torch.randn((m, k), device=dev).to(torch.bfloat16)
            refo = x.double() @ w.double().t()
            gs, names = [], []
            for (MT, ST, WK, CS, D9) in cfgs:
                KU = KB // CS // WK
                if KU * CS * WK != KB or KU < 1: continue
                if (layer, n, WK, CS) not in ust_cache:
                    ust_cache[(layer, n, WK, CS)] = comp["units"][:S].view(S, CS, WK, KU, 1536).permute(3, 0, 1, 2, 4).reshape(KU, S * CS * WK, 1536).contiguous()
                ust = ust_cache[(layer, n, WK, CS)]
                if D9:
                    if (layer, n, WK, CS, 9) not in ust_cache: ust_cache[(layer, n, WK, CS, 9)] = units_d9(ust)
                    ust = ust_cache[(layer, n, WK, CS, 9)]
                try:
                    esc = plan_rd(S, KB, WK, CS, rows, cols, hb, lb).to(dev)
                except AssertionError:
                    continue
                o = torch.empty((m, n), dtype=torch.bfloat16, device=dev); keep += [o, esc]
                f = (lambda o=o, esc=esc, ust=ust, MT=MT, ST=ST, WK=WK, CS=CS, D9=D9: ext.rd_run(ust, x, o, esc, KB, comp["base"], MT, ST, WK, CS, 1, D9))
                f(); torch.cuda.synchronize()
                err = float((o.double() - refo).norm() / refo.norm())
                if err > 5e-3:
                    names.append(f"{(MT, ST, WK, CS, D9)} BAD {err:.1e}"); continue
                gs.append(_graph(f)); names.append((MT, ST, WK, CS, D9))
            ob = torch.empty((m, n), dtype=torch.bfloat16, device=dev); keep.append(ob)
            gs.append(_graph(lambda: torch.mm(x, w.t(), out=ob)))
            tt = tg(gs + [gfix])
            fix = tt[-1]
            res = sorted(((t - fix, nm) for t, nm in zip(tt[:-2], [nm for nm in names if not isinstance(nm, str)])), key=lambda r: r[0])
            bad = [nm for nm in names if isinstance(nm, str)]
            std = {nm[:4]: t for t, nm in res if nm[4] == 0}
            cmp_ = " ; std vs d9: " + ", ".join(f"{k} {std[k]:.2f}/{t:.2f}" for t, nm in res if nm[4] == 1 for k in [nm[:4]] if k in std)
            print(f"P26 {layer} m={m}: cuBLAS {tt[-2] - fix:.2f} | " + " | ".join(f"{nm} {t:.2f}" for t, nm in res[:6]) + cmp_ + (" | BAD " + ",".join(bad) if bad else ""), flush=True)
            del gs
    print(f"P26 done {time.time() - t_start:.0f}s", flush=True)

'''
probe = probe.replace('@@RD@@', rd_src)
pi = s.index('def prepare(weights: Weights):')
s = s[:pi] + probe.lstrip('\n') + '\n' + s[pi:]
s = s.replace('    _get_ext()\n    # autotune', '    _probe26(dev, weights)\n    CANDS.clear()\n    # autotune', 1)
assert '_probe26(dev, weights)' in s
open(root + 'probe/probe26.py', 'w').write(s)
print('wrote probe/probe26.py', len(s))
