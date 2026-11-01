# Build scratch/runs31/probe_ow.py = sub_v119ow (v118u + OW one-way skewed pair exchange for unpooler m = 128) + [owtl]
# per-rank wqx timelines (first k-block / loop end / sent / received / end, medians over 6 cold-L2 runs) of every
# unpooler m = 128 wqx candidate, printed after the tuner. The tuner's [tune] unpooler m=128 line is the same-run A/B.
SRC, DST = 'scratch/runs31/sub_v119ow.py', 'scratch/runs31/probe_ow.py'
src = open(SRC).read()
n0 = len(src)

def sub1(old, new):
    global src
    assert src.count(old) == 1, (src.count(old), old[:100])
    src = src.replace(old, new)

sub1('load_inline("muse_proj_v119ow"', 'load_inline("muse_proj_ow1"')
HOOK = r'''
def _ow_tl(st, weights):
    # [owtl] H200 diagnostic: per-rank median globaltimer stamps (us from the first CTA start, median over 6 cold-L2
    # runs) of the wqx unpooler m=128 candidates: first k-block / loop end / sent / received / end (r0 = owner).
    ext = _get_ext()
    layer, m = "unpooler", 128
    N, K = weights[layer].shape
    dev = weights[layer].device
    x = torch.randn(m, K, device=dev).to(torch.bfloat16)
    out = torch.empty(m, N, device=dev, dtype=torch.bfloat16)
    fl = torch.empty(64 << 20, dtype=torch.float32, device=dev)
    for ch in CANDS.get((layer, m), []):
        if ch[0] != "wqx" or (layer, ch) not in st["plans"]:
            continue
        try:
            ust_, esc_, kbs_ = st["plans"][(layer, ch)]
            S = ch[3]
            G = (N // 128) * S
            dbg = torch.zeros(G * 16, dtype=torch.int64, device=dev)
            runs = []
            for rep in range(8):
                dbg.zero_(); fl.sum(); torch.cuda.synchronize()
                ext.wqx_run(ust_, x, out, esc_, st[layer + "_KB"], st[layer + "_base"], ch[1], ch[2], ch[3], dbg, ch[4], kbs_, st["wqx_dumf"], st["wqx_dumi"])
                torch.cuda.synchronize()
                if rep >= 2:
                    runs.append(dbg.view(G, 16).clone())
            r = torch.stack(runs).double()
            t0 = r[:, :, 0].min(dim=1, keepdim=True).values
            rel = ((r - t0[:, :, None]) / 1e3).median(dim=0).values
            parts = []
            for ks in range(S):
                sel = rel[ks::S]
                parts.append(f"r{ks} " + "/".join(f"{sel[:, k].median().item():.2f}" for k in (1, 2, 3, 4, 6)) + f" max end {sel[:, 6].max().item():.2f}")
            print(f"[owtl] {layer} m={m} {ch} kbs {kbs_.tolist()} first/loopend/sent/recv/end: " + " | ".join(parts), flush=True)
        except Exception as e_:
            print(f"[owtl] {ch} failed: {str(e_)[:120]}", flush=True)

'''
i = src.index('\ndef prepare(')
src = src[:i] + '\n' + HOOK + src[i:]
sub1('''        print(f"[occ] failed: {str(_e)[:80]}", flush=True)
    return st
''', '''        print(f"[occ] failed: {str(_e)[:80]}", flush=True)
    try:
        _ow_tl(st, weights)
    except Exception as _e:
        print(f"[owtl] failed: {str(_e)[:120]}", flush=True)
    return st
''')
open(DST, 'w').write(src)
print(SRC, '->', DST, n0, len(src))
