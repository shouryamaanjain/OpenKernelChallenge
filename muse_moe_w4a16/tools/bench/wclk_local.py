"""Local check of the W-loop clock stamps (MOE_WU slots 93+2k / 94+2k vs the unit's ns stamps)."""
import sys, importlib.util, torch, fcntl
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('m', '/work/muse_moe_w4a16/sub_v145.py'); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.TRACE = True
m.EXTRA_FLAGS = ['-DMOE_WT', '-DMOE_WU', '-DTRACE_SMEM']
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = m.prepare(w)
d = ref.generate_input(bs=256, sharding='ep8', seed=20059, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
for _ in range(3):
    m.kernel_fn(d, st)
torch.cuda.synchronize()
tr = m._module(256).get_trace().view(132, 128).cpu().long()
gz = []
for b in range(132):
    for k in range(8):
        c0, c1 = int(tr[b, 93 + 2 * k]), int(tr[b, 94 + 2 * k]); n0, n1 = int(tr[b, 10 + 5 * k + 1]), int(tr[b, 10 + 5 * k + 2])
        if c1 > c0 and n1 > n0 and n1 - n0 < 10 ** 6 and int(tr[b, 50 + k]) > 0:
            gz.append((c1 - c0) / (n1 - n0))
gz.sort()
print('W-loop clock samples', len(gz), 'p10/p50/p90', gz[len(gz) // 10] if gz else None, gz[len(gz) // 2] if gz else None, gz[len(gz) * 9 // 10] if gz else None)
# the traced (first) W unit: its loop span in cycles vs the sum of warp 0's per-stage wait + compute (stages 2-31)
rows = []
for b in range(132):
    nv = int(tr[b, 92])
    if nv not in (16, 32, 48, 64):
        continue
    c0, c1 = int(tr[b, 93]), int(tr[b, 94])
    st = [int(tr[b, 60 + s]) for s in range(2, 32)]
    if c1 <= c0 or min(st) <= 0:
        continue
    ssum = sum(((v >> 20) & 0xFFFFF) + (v & 0xFFFFF) for v in st)
    rows.append((nv, (c1 - c0) / 31, ssum / 30))
import statistics
for nv in sorted(set(r[0] for r in rows)):
    v = [r for r in rows if r[0] == nv]
    print(f"N{nv}: CTAs {len(v)} loop cycles/stage {statistics.median(r[1] for r in v):.0f}  warp-0 wait+compute/stage {statistics.median(r[2] for r in v):.0f}")
