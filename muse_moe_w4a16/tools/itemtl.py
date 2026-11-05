"""Per-item timelines (kind-tagged item completions, sub_*it.py builds) on the lab's diagnostic routings: per CTA the
sequence of (kind, duration); summary of where time goes. usage: python tools/itemtl.py sub.py [shapes] [reps]"""
import sys, importlib.util, torch, fcntl, re, statistics, collections
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sub.TRACE = True
lab = open('/work/muse_moe_w4a16/tools/lab_template.py').read()
ns = {'torch': torch}
exec(re.search(r'(_DIAG_COUNTS = \{.*?\n\}\n)', lab, re.S).group(1), ns)
exec(re.search(r'(def _diag_inputs\(.*?"config": \{.*?\}\}\n)', lab, re.S).group(1), ns)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
shapes = sys.argv[2].split(',') if len(sys.argv) > 2 else ['v16']
KN = {1: 'a', 2: 'A', 3: 'w', 4: 'W'}  # a: A-W13, A: A-W2, w: W-W13 unit, W: W-W2 unit
for name in shapes:
    bs, counts = ns['_DIAG_COUNTS'][name]
    d = ns['_diag_inputs'](bs, counts, 'cuda')
    for _ in range(2): sub.kernel_fn(d, st)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): sub.kernel_fn(d, st)
    flush.sum(); torch.cuda.synchronize()
    g.replay(); torch.cuda.synchronize()
    tr = sub._module().get_trace().view(132, 128).cpu().long()
    t0 = int(tr[:, 0][tr[:, 0] > 0].min())
    rows = []
    for b in range(132):
        d0 = (int(tr[b, 2]) - t0) / 1000 if tr[b, 2] >= t0 else None
        its = []
        for k in range(100):
            v = int(tr[b, 10 + k])
            if v < t0 or v - t0 > 5e6: break
            its.append((((v & ~7) - t0) / 1000, v & 7))
        end = (int(tr[b, 7]) - t0) / 1000
        done = (int(tr[b, 5]) - t0) / 1000
        rows.append((b, d0, its, done, end))
    # summaries: per kind, durations (item end - previous item end)
    dur = collections.defaultdict(list)
    for b, d0, its, done, end in rows:
        prev = d0
        for t, k in its:
            if prev is not None: dur[k].append(t - prev)
            prev = t
    print(f'{name}: kernel end max {max(r[4] for r in rows):.1f}, consumer done min/med/max {min(r[3] for r in rows):.1f}/'
          f'{statistics.median(r[3] for r in rows):.1f}/{max(r[3] for r in rows):.1f}')
    for k in sorted(dur):
        v = sorted(dur[k])
        print(f'{name}: kind {KN.get(k, k)} n {len(v):5d} dur med {v[len(v)//2]:6.2f} p90 {v[int(len(v)*0.9)]:6.2f} max {v[-1]:6.2f} sum/CTA {sum(v)/132:6.1f}')
    # the latest CTAs: their sequences, compressed (runs of A items)
    for b, d0, its, done, end in sorted(rows, key=lambda r: -r[3])[:4] + sorted(rows, key=lambda r: r[3])[:2]:
        seq, prev, run = [], d0, None
        for t, k in its:
            du = t - prev; prev = t
            if k in (1, 2):
                if run and run[0] == k: run[1] += 1; run[2] += du; run[3] = max(run[3], du)
                else:
                    if run: seq.append(f'{KN[run[0]]}x{run[1]}:{run[2]:.1f}(max {run[3]:.1f})')
                    run = [k, 1, du, du]
            else:
                if run: seq.append(f'{KN[run[0]]}x{run[1]}:{run[2]:.1f}(max {run[3]:.1f})'); run = None
                seq.append(f'{KN[k]}:{du:.1f}@{t:.0f}')
        if run: seq.append(f'{KN[run[0]]}x{run[1]}:{run[2]:.1f}(max {run[3]:.1f})')
        print(f'{name}: cta {b:3d} d0 {d0:.1f} done {done:.1f} | ' + ' '.join(seq), flush=True)
