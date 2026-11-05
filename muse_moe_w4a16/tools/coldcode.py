"""Cost of cold instruction fetch: time call B (cold weights) right after a flush (code cold in L2) vs right after a
call A on DIFFERENT experts (code warm in L2, B's weights still cold). usage: python tools/coldcode.py sub.py [shapes]"""
import sys, importlib.util, torch, fcntl, statistics, re
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
lab = open('/work/muse_moe_w4a16/tools/lab_template.py').read()
ns = {'torch': torch}
exec(re.search(r'(_DIAG_COUNTS = \{.*?\n\}\n)', lab, re.S).group(1), ns)
exec(re.search(r'(def _diag_inputs\(.*?"config": \{.*?\}\}\n)', lab, re.S).group(1), ns)
shapes = sys.argv[2].split(',') if len(sys.argv) > 2 else list(ns['_DIAG_COUNTS'])
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
for name in shapes:
    bs, counts = ns['_DIAG_COUNTS'][name]
    if len(counts) > 16:
        continue
    dA = ns['_diag_inputs'](bs, counts, 'cuda')
    dB = ns['_diag_inputs'](bs, counts, 'cuda')
    off = 16 if len(counts) <= 16 else 0
    ids = dB['topk_ids'].clone(); loc = ids < 32
    ids[loc] = (ids[loc] + off) % 32  # same structure, experts shifted by 16: B's weights untouched by A
    dB['topk_ids'] = ids
    gA, gB = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    for _ in range(2):
        sub.kernel_fn(dA, st); sub.kernel_fn(dB, st)
    torch.cuda.synchronize()
    with torch.cuda.graph(gA):
        sub.kernel_fn(dA, st)
    with torch.cuda.graph(gB):
        sub.kernel_fn(dB, st)
    cold, warm = [], []
    for rep in range(30):
        for mode in ((0, 1) if rep % 2 == 0 else (1, 0)):
            flush.sum()
            if mode == 1:
                gA.replay()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gB.replay(); b.record()
            torch.cuda.synchronize()
            (cold if mode == 0 else warm).append(a.elapsed_time(b) * 1e3)
    c, wm = statistics.median(cold), statistics.median(warm)
    print(f"{name:5s} B after flush {c:7.1f} us | B after A (code warm, B weights cold) {wm:7.1f} us | diff {c - wm:5.1f} us", flush=True)
