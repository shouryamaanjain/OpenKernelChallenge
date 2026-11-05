"""Fine startup timeline (FT slots 90-101) of a traced submission on the lab's diagnostic routings, judge-like (graph
replay after an L2 flush). usage: python tools/ftrace2.py sub_ft.py [shapes] [flags...]"""
import sys, importlib.util, torch, fcntl, re
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sub.TRACE = True
if len(sys.argv) > 3:
    sub.EXTRA_FLAGS = sys.argv[3:]
lab = open('/work/muse_moe_w4a16/tools/lab_template.py').read()
ns = {'torch': torch}
exec(re.search(r'(_DIAG_COUNTS = \{.*?\n\}\n)', lab, re.S).group(1), ns)
exec(re.search(r'(def _diag_inputs\(.*?"config": \{.*?\}\}\n)', lab, re.S).group(1), ns)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
shapes = sys.argv[2].split(',') if len(sys.argv) > 2 else ['d1', 'v1', 'd16n', 'v32']
ST = [(90, 'idsIss'), (91, 'sync1'), (92, 'idsIn'), (93, 'cnt'), (94, 'bo<'), (111, 'TMA0'), (95, 'bo>'), (96, 'cpaw1'),
      (112, 'pairs'), (1, 'sync'), (97, 'prod'), (110, 'pTMA'), (98, 'load'), (99, 'ldesc0'), (113, 'cloop'), (2, 'data0'),
      (102, 'sdec'), (103, 'scpa'), (104, 'sbp'), (105, 'swait'), (106, 'sbar'), (100, 'B0'), (10, 'U0'), (101, 'red0'), (11, 'U1'), (12, 'U2'), (13, 'U3')]
for name in shapes:
    bs, counts = ns['_DIAG_COUNTS'][name]
    d = ns['_diag_inputs'](bs, counts, 'cuda')
    for _ in range(2): sub.kernel_fn(d, st)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): sub.kernel_fn(d, st)
    rows = []
    for rep in range(5):
        flush.mul_(1.0000001); torch.cuda.synchronize()
        g.replay(); torch.cuda.synchronize()
        tr = sub._module().get_trace().view(132, 128).double()
        t0 = tr[:, 0][tr[:, 0] > 0].min()
        rel = (tr - t0) / 1000.0
        row = {}
        for k, nm in ST:
            c = rel[:, k]; c = c[(tr[:, k] >= t0) & (c < 5000)]
            row[nm] = c.median().item() if len(c) else float('nan')
        end = rel[:, 7][tr[:, 7] >= t0]
        row['end'] = end.max().item() if len(end) else float('nan')
        rows.append(row)
    import statistics
    print(f'{name:5s} ' + ' '.join(f'{nm} {statistics.median(r[nm] for r in rows):.2f}' for _, nm in ST) + f' end {statistics.median(r["end"] for r in rows):.2f}', flush=True)
