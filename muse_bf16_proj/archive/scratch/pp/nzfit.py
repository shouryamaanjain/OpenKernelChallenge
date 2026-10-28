# window fit of the router hi / lo 13-bit formats over weight seeds: zero-coded (current) vs split_nz (no zero codes)
import sys, math, torch, re
src = open('/work/muse_bf16_proj/scratch/agent_router2/make_rq.py').read()
i = src.index('def split_nz(r):'); j = src.index('def pack_z1(')
exec(src[i:j])
def rng(t):
    u = t.contiguous().view(torch.int16).int() & 0xFFFF
    nz = (u & 0x7FFF) != 0
    E = ((u >> 8) & 0x7F)[nz]
    return int(E.min()), int(E.max()), int((~nz).sum())
fz = fn = 0
N = int(sys.argv[1])
for seed in range(N):
    g = torch.Generator(device='cuda').manual_seed(seed)
    w = None
    for name, (n, k) in [("qkv_gate", (2304, 8192)), ("o", (8192, 1024)), ("pooler", (4096, 8192)), ("unpooler", (8192, 4096)), ("router", (256, 8192))]:
        t = torch.randn((n, k), generator=g, device='cuda') / math.sqrt(k)
        if name == 'router': w = t.float()
    hi = w.to(torch.bfloat16); lo = (w - hi.float()).to(torch.bfloat16)
    (hmn, hmx, hz), (lmn, lmx, lz) = rng(hi), rng(lo)
    ok_z = hmx - hmn <= (14 if hz else 15) and lmx - lmn <= 14     # hi zero code only if needed (HZC), lo always zero-coded
    h2, l2 = split_nz(w)
    (hmn2, hmx2, hz2), (lmn2, lmx2, lz2) = rng(h2), rng(l2)
    ok_n = hz2 == 0 and lz2 == 0 and hmx2 - hmn2 <= 15 and lmx2 - lmn2 <= 15
    fz += not ok_z; fn += not ok_n
    if not ok_z or not ok_n:
        print(f"seed {seed}: zc {ok_z} (hi {hmn}..{hmx} z{hz}, lo {lmn}..{lmx} z{lz}) | nz {ok_n} (hi {hmn2}..{hmx2}, lo {lmn2}..{lmx2})")
print(f"fails over {N} seeds: zero-coded {fz}, split_nz {fn}")
