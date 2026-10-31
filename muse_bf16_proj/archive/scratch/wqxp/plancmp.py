import sys, torch
sys.path.insert(0, '/work/muse_bf16_proj/scratch/wqxp'); sys.path.insert(0, '/work/muse_bf16_proj/scratch/agent_m128b')
import wqk2_host as kh
src = open('/work/muse_bf16_proj/probe_kt1.py').read()
def grab(name):
    i = src.index(f"\ndef {name}(")
    j = src.index("\ndef ", i + 5)
    return src[i:j]
ns = {"torch": torch}
exec(grab("_nat_lane_elem"), ns)
exec(grab("plan_wqx"), ns)
exec(grab("plan_wqkl"), ns)
g = torch.Generator().manual_seed(1)
for (N, K, S) in [(4096, 8192, 2), (8192, 4096, 1), (8192, 1024, 1)]:
    KB = K // 64
    starts = [0, KB // 2, KB] if S == 2 else [0, KB]
    ne = 3000
    rows = torch.randint(N, (ne,), generator=g); cols = torch.randint(K, (ne,), generator=g); hb = torch.randint(256, (ne,), generator=g)
    a = ns["plan_wqkl"](N // 16, KB, starts, rows, cols, hb)
    b = kh.plan_wqkl(N // 16, KB, starts, rows, cols, hb, ev=True)
    print(N, K, S, "match" if torch.equal(a, b) else "DIFF", tuple(a.shape))
