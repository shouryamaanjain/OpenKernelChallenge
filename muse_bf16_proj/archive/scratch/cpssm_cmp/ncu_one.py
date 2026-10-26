# One kernel config for ncu (launch 3x, profile the last): python3 ncu_one.py layer name
# names as in cmp.py RUNS. Reuses cmp.py's cached builds (same instance lists -> same extension hashes).
import sys, torch
sys.argv, args = sys.argv[:1], sys.argv[1:]
import cmp as C
from cps_port import *
layer, name = args
ext_t = p32_build_theirs(open(C.HERE + '/cpssm_theirs.cu').read(), [C.T_INST[k] for k in C.T_INST], 'cmp_theirs')
ext_r = p32_build_rd(open(C.ROOT + '/src/rd.cu').read(), [C.R_INST[k] for k in C.R_INST], 'cmp_rd',
                     extra_src=open(C.HERE + '/rdx_kern.cu').read())
W = C.ref.generate_weights(C.ref.WEIGHTS_SEED)
w = W[layer].contiguous(); n, K = w.shape
x = C.ref.generate_input(16, layer, seed=7)['x']
o = torch.empty((16, n), dtype=torch.bfloat16, device='cuda')
nm, kind, ik, cfg = [r for r in C.RUNS[layer] if r[0] == name][0]
if kind == 'T':
    sp = p32_pack_theirs(w, cfg); iid = list(C.T_INST).index(ik)
    fn = lambda: p32_launch_theirs(ext_t, iid, sp, x, o, cfg)
else:
    comp = C.sub.compress_bf16(w); S, KB = comp['S'], comp['KB']
    rows, cols, hb, lb = comp['rows'].cpu(), comp['cols'].cpu(), comp['hb'].cpu(), comp['lb'].cpu()
    WK, ef = cfg
    esc = (C.sub.plan_rd(S, KB, WK, 1, rows, cols, hb, lb) if ef == 'r16' else
           p32_rd_esc4(rows, cols, hb, comp['base'], S, KB, WK, C.sub.perm_lane_elem)).cuda()
    ust = p32_rd_stream(comp['units'], S, KB, WK); iid = list(C.R_INST).index(ik)
    fn = lambda: ext_r.p32_rd(iid, ust, x, o, esc, KB, comp['base'], 0)
for _ in range(3):
    fn()
torch.cuda.synchronize()
print('ok', layer, name, float((o.double() - x.double() @ w.double().t()).norm() / (x.double() @ w.double().t()).norm()))
