"""Per-W-unit timing (sub_v128wu -DMOE_TRACE -DMOE_WT -DMOE_WU): for every W unit of warp 0 (first 8 per CTA):
stage-0 wait (unit start -> first stage's data), the 32-stage loop, the epilogue, the post (W13: + inter-row ack);
and the first W unit's per-stage wait / compute (cycles) incl. stages 0-1.
usage: python tools/wutrace.py sub_v128wu.py [bs ...] [-- extra flags]"""
import sys, importlib.util, fcntl, statistics, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
args = sys.argv[2:]
extra = []
if '--' in args:
    i = args.index('--'); extra = args[i + 1:]; args = args[:i]
bss = [int(a) for a in args] or [32, 128, 256]
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sub.EXTRA_FLAGS = ['-DMOE_TRACE', '-DMOE_WT', '-DMOE_WU'] + extra
sub.TRACE = True
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
mod = sub._module()
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.empty(64 << 20, dtype=torch.float32, device='cuda')
med = lambda v: statistics.median(v) if v else float('nan')
for bs in bss:
    cls = {}
    wst = {}
    ends = []
    for seed in range(4):
        d = ref.generate_input(bs=bs, sharding='ep8', seed=777 + seed, device='cuda')
        for rep in range(2):
            flush.fill_(1.0); torch.cuda.synchronize()
            sub.kernel_fn(d, st); torch.cuda.synchronize()
        tr = mod.get_trace().view(132, 128).cpu().long()
        t00 = tr[:, 0].min().item()
        ends.append((tr[:, 7].max().item() - t00) / 1000)
        for b in range(132):
            for k in range(8):
                t = [tr[b, 10 + 5 * k + j].item() for j in range(5)]
                meta = tr[b, 50 + k].item()
                if t[4] <= 0 or meta <= 0 or min(t) < t00 or max(t) - t00 > 10**7:
                    continue
                nv, kind = meta & 0xFF, (meta >> 8) & 0xF
                c = cls.setdefault((kind, nv), [])
                c.append(((t[1] - t[0]) / 1000, (t[2] - t[1]) / 1000, (t[3] - t[2]) / 1000, (t[4] - t[3]) / 1000,
                          (t[4] - t[0]) / 1000, (t[0] - t00) / 1000))
            nvw = tr[b, 92].item()
            for s in range(32):
                v = tr[b, 60 + s].item()
                if v <= 0: continue
                wst.setdefault((nvw, s), []).append(((v >> 20) & 0xFFFFF, v & 0xFFFFF))
    print(f'bs {bs}: kernel end med {med(ends):.1f} us', flush=True)
    for (kind, nv), c in sorted(cls.items()):
        print(f'  {"W13" if kind == 3 else "W2 "} N{nv:<3d} n {len(c):4d}: stage-0 wait {med([x[0] for x in c]):5.2f} | loop {med([x[1] for x in c]):6.2f} '
              f'({med([x[1] for x in c]) * 1000 / 31:4.0f} ns/stage) | epilogue {med([x[2] for x in c]):5.2f} | post {med([x[3] for x in c]):5.2f} | '
              f'total {med([x[4] for x in c]):6.2f} us (start med {med([x[5] for x in c]):6.1f})', flush=True)
    for nvw in sorted(set(k[0] for k in wst)):
        row = []
        for s in (0, 1, 2, 3, 8, 16, 31):
            v = wst.get((nvw, s), [])
            if v: row.append(f's{s} {med([x[0] for x in v]):.0f}/{med([x[1] for x in v]):.0f}')
        print(f'  first W unit N{nvw}: wait/compute cycles ' + '  '.join(row), flush=True)
