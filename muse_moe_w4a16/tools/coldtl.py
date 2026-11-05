"""Where does the cold-code cost land? Traced build: call B after a flush (cold) vs after a call A on other experts
(code warm), timeline columns of the last traced call. usage: python tools/coldtl.py sub.py [shapes]"""
import sys, importlib.util, torch, fcntl, re, statistics
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sub.TRACE = True
lab = open('/work/muse_moe_w4a16/tools/lab_template.py').read()
ns = {'torch': torch}
exec(re.search(r'(_DIAG_COUNTS = \{.*?\n\}\n)', lab, re.S).group(1), ns)
exec(re.search(r'(def _diag_inputs\(.*?"config": \{.*?\}\}\n)', lab, re.S).group(1), ns)
shapes = sys.argv[2].split(',') if len(sys.argv) > 2 else ['d1', 'v1', 'd16n']
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
mod = sub._module(1) if hasattr(sub, '_bucket') else sub._module()
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
COLS = [(1, 'routed'), (2, 'data0'), (10, 'U0'), (3, 'W2data'), (5, 'done'), (4, 'red'), (6, 'comb'), (7, 'end')]
for name in shapes:
    bs, counts = ns['_DIAG_COUNTS'][name]
    dA = ns['_diag_inputs'](bs, counts, 'cuda'); dB = ns['_diag_inputs'](bs, counts, 'cuda')
    ids = dB['topk_ids'].clone(); loc = ids < 32; ids[loc] = (ids[loc] + 16) % 32; dB['topk_ids'] = ids
    m = sub._module(bs) if hasattr(sub, '_bucket') else sub._module()
    gA, gB = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    for _ in range(2):
        sub.kernel_fn(dA, st); sub.kernel_fn(dB, st)
    torch.cuda.synchronize()
    with torch.cuda.graph(gA):
        sub.kernel_fn(dA, st)
    with torch.cuda.graph(gB):
        sub.kernel_fn(dB, st)
    acc = {0: {c: [] for c, _ in COLS}, 1: {c: [] for c, _ in COLS}}
    for rep in range(12):
        for mode in ((0, 1) if rep % 2 == 0 else (1, 0)):
            flush.sum()
            if mode == 1:
                gA.replay()
            torch.cuda.synchronize()
            gB.replay()
            torch.cuda.synchronize()
            tr = m.get_trace().view(132, 128).cpu().long()
            t0 = int(tr[:, 0][tr[:, 0] > 0].min())
            for c, _ in COLS:
                v = tr[:, c]; v = v[v >= t0]
                if v.numel():
                    acc[mode][c].append((v.double() - t0).median().item() / 1000 if c not in (5, 6, 7, 4) else (v.double() - t0).max().item() / 1000)
    line = []
    for c, nm in COLS:
        a, b = acc[0][c], acc[1][c]
        if a and b:
            line.append(f"{nm} {statistics.median(a):5.1f}/{statistics.median(b):5.1f}")
    print(f"{name:5s} cold/warm: " + " | ".join(line), flush=True)
