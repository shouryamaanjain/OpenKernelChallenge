# One config for ncu (launch 3x; profile the last with --launch-skip 2): python3 ncu_one.py layer m name
# name: a THEIRS / RD_VARIANTS name from variants.py (same builds as cmp.py when the instance lists match)
import os, sys, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, '/work/muse_bf16_proj')
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
import importlib.util
import reference as ref
from theirs_port import *
from rdl import *
from variants import THEIRS, RD_VARIANTS
layer, m, name = sys.argv[1], int(sys.argv[2]), sys.argv[3]
W = ref.generate_weights(ref.WEIGHTS_SEED)
if layer == 'router':   # names: T_rt or rrt:S:WK:P:OPT
    import cmp_router as CR
    x = ref.generate_input(m, 'router', seed=7)['x']
    o = torch.empty((m, 256), dtype=torch.float32, device='cuda')
    w = W['router'].contiguous()
    if name == 'T_rt':
        ext = CR.build([])
        wpk = CR.p40_rt_pack(w)
        fn = lambda: CR.p40_rt_launch(ext, wpk, x, o)
    else:
        s_, wk_, p_, o_ = [int(v) for v in name.split(':')[1:]]
        ext = CR.build([(CR.mt_of(m), s_, wk_, p_, o_)])
        spec = importlib.util.spec_from_file_location('sub55', '/work/muse_bf16_proj/sub_v55.py')
        sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
        hi = w.to(torch.bfloat16); lo = (w - hi.float()).to(torch.bfloat16)
        bu = torch.stack([sub.bf16_units(hi), sub.bf16_units(lo)], dim=2).reshape(16, 256, 2048).cuda()
        u = CR.p40t_units(bu, s_, wk_, rank_major=bool(o_ & 4))
        fn = lambda: CR.p40t_launch(ext, 0, u, x, o)
    NL = int(os.environ.get('NCU_LAUNCHES', '3'))
    for _ in range(NL):
        rc = fn()
    torch.cuda.synchronize()
    print('ok router', m, name, rc)
    sys.exit(0)
w = W[layer][:1024] if (layer == 'unpooler' and m <= 8) else W[layer]
w = w.contiguous(); n, K = w.shape
x = ref.generate_input(m, layer, seed=7)['x']
o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
tv = [v for v in THEIRS.get((layer, m), []) if v['name'] == name]
if tv:
    v = tv[0]
    srcs = {f: open(os.path.join(HERE, 'theirs', f)).read() for f in os.listdir(os.path.join(HERE, 'theirs')) if f.endswith('.cu')}
    if v['fam'] == 'olayer':
        ext = p40_build_theirs(srcs, {}, [v['inst']], 'smc_ncu_t')
        wpk = p40_olayer_pack(w)
        fn = lambda: p40_launch_olayer(ext, 0, wpk, x, o)
    else:
        ext = p40_build_theirs(srcs, {v['fam']: [v['inst']]}, [], 'smc_ncu_t')
        sp = p40_pack(w, v['fmt'], v['cfg'])
        fn = lambda: p40_launch_theirs(ext, v['fam'], 0, sp, x, o)
else:
    inst = [i for nm, i in RD_VARIANTS[(layer, m)] if nm == name][0]
    spec = importlib.util.spec_from_file_location('sub52', '/work/muse_bf16_proj/sub_v52.py')
    sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
    ext = p40r_build(open('/work/muse_bf16_proj/src/rd.cu').read(), [inst], 'smc_ncu_r')
    comp = sub.compress_bf16(w); S, KB = comp['S'], comp['KB']
    rows, cols, hb, lb = comp['rows'].cpu(), comp['cols'].cpu(), comp['hb'].cpu(), comp['lb'].cpu()
    mt, st, wk, cs, kuc, code = inst
    wr = p40r_wr(code)
    ust = p40r_units(comp['units'], S, KB, wk, cs, wr)
    esc = p40r_records(S, KB, wk, cs, wr, rows, cols, hb, lb, sub._records).cuda()
    fn = lambda: p40r_launch(ext, 0, ust, x, o, esc, KB, comp['base'], 0)
NL = int(os.environ.get('NCU_LAUNCHES', '3'))
for _ in range(NL):
    rc = fn()
torch.cuda.synchronize()
r = x.double() @ w.double().t()
print('ok', layer, m, name, rc, float((o.double() - r).norm() / r.norm()))
