# agent_router4 task (a): how often do the 13-bit windows fail? hi / lo exponent ranges of the router W (FP32 [256, 8192])
# under SGLang's split (hi = bf16(w), lo = bf16(w - hi)) and split_nz, for generate_weights seeds and stress variants,
# and the range of lo's exponent relative to hi's (delta = e(hi) - e(lo) - 8, bounded by the split's construction).
import sys, math, importlib.util, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('subm', '/work/muse_bf16_proj/sub_v102s.py')
SUBM = importlib.util.module_from_spec(spec); spec.loader.exec_module(SUBM)


def efield(t):   # bf16 tensor -> (E7 = exponent >> 1, full exponent e, nonzero mask)
    u = t.contiguous().view(torch.int16).int() & 0xFFFF
    return (u >> 8) & 0x7F, (u >> 7) & 0xFF, (u & 0x7FFF) != 0


def window(t, zero_code):
    E7, e, nz = efield(t)
    if not bool(nz.any()):
        return 'all-zero'
    zeros = int((~nz).sum())
    span = int(E7[nz].max()) - int(E7[nz].min()) + 1
    cap = 15 if zero_code else 16
    ok = span <= cap and (zero_code or zeros == 0)
    return f'{"ok " if ok else "BAD"} E7 span {span:2d}/{cap} zeros {zeros}'


def rel(hi, lo):
    _, eh, nzh = efield(hi)
    _, el, nzl = efield(lo)
    both = nzh & nzl
    d = (eh - el - 8)[both]
    return f'delta [{int(d.min())}, {int(d.max())}] lo==0 {int((~nzl).sum())} hi==0 {int((~nzh).sum())}'


def variants(w, seed):
    g = torch.Generator(device=w.device).manual_seed(1000 + seed)
    out = [('plain', w)]
    o = w.clone(); idx = torch.randint(w.numel(), (w.numel() // 100,), generator=g, device=w.device); o.view(-1)[idx] *= 30
    out.append(('outliers x30 1%', o))
    o = w.clone(); idx = torch.randint(w.numel(), (64,), generator=g, device=w.device); o.view(-1)[idx] *= 1000
    out.append(('outliers x1000 64', o))
    o = w.clone(); idx = torch.randint(w.numel(), (w.numel() // 1000,), generator=g, device=w.device); o.view(-1)[idx] = 0
    out.append(('zeros 0.1%', o))
    o = w.clone(); o.view(-1)[idx[:16]] = 1e-12
    out.append(('16 tiny 1e-12', o))
    o = (w.to(torch.bfloat16)).float()
    out.append(('bf16-exact (lo == 0)', o))
    out.append(('scaled x64', w * 64))
    return out


for seed in range(int(sys.argv[1]) if len(sys.argv) > 1 else 20):
    w = ref.generate_weights(seed)['router'].float()
    for nm, v in variants(w, seed) if seed < 3 else [('plain', w)]:
        hi = v.to(torch.bfloat16); lo = (v - hi.float()).to(torch.bfloat16)
        hn, ln = SUBM.split_nz(v)
        print(f'seed {seed:2d} {nm:22s} | std hi {window(hi, False)} | hi HZC {window(hi, True)} | lo LZC {window(lo, True)} '
              f'| nz hi {window(hn, False)} | nz lo {window(ln, False)} | {rel(hi, lo)} | nz {rel(hn, ln)}', flush=True)
