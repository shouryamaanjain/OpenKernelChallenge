# how often do Gaussian router weights (reference.generate_weights, random seeds) fit the rq 13-bit window formats?
import sys, math, torch
sys.path.insert(0, '/work/muse_bf16_proj')
def fields(t, zero_code):
    u = t.contiguous().view(torch.int16).int() & 0xFFFF
    E = (u >> 8) & 0x7F
    nz = (u & 0x7FFF) != 0
    nzeros = int((~nz).sum())
    En = E[nz]
    base = int(En.max()) - 15
    lo_ok = int(En.min()) >= base + (1 if zero_code else 0)
    return nzeros, int(En.max()), int(En.min()), lo_ok
for seed in range(int(sys.argv[1]), int(sys.argv[2])):
    g = torch.Generator(device='cuda').manual_seed(seed)
    w = None
    for name, (n, k) in [("qkv_gate", (2304, 8192)), ("o", (8192, 1024)), ("pooler", (4096, 8192)), ("unpooler", (8192, 4096)), ("router", (256, 8192))]:
        t = torch.randn((n, k), generator=g, device='cuda') / math.sqrt(k)
        if name == 'router': w = t.float()
    hi = w.to(torch.bfloat16); lo = (w - hi.float()).to(torch.bfloat16)
    zh, hmax, hmin, hok = fields(hi, False)
    zl, lmax, lmin, lok = fields(lo, True)
    _, _, _, hokz = fields(hi, True)
    print(f"seed {seed}: hi zeros {zh} E {hmin}..{hmax} fit(noZC) {hok and zh == 0} fit(ZC) {hokz} | lo zeros {zl} E {lmin}..{lmax} fit(ZC) {lok}")
