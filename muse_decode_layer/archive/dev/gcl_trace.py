"""Per-CTA timeline of wgemm_cl (trace build): entry, first stage, mid, loop end, reduce start, reduce end, exit."""
import sys, importlib.util, torch, statistics, fcntl
sys.path.insert(0, '/work/muse_decode_layer')
import reference as ref
path = sys.argv[1]
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
spec = importlib.util.spec_from_file_location('subx', path); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
ext = sub._load()
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
router = w["router"].float(); hi = router.to(torch.bfloat16); lo = (router - hi.float()).to(torch.bfloat16)
mats = {"o": (w["o"].contiguous(), 2), "unp": (w["unpooler"].contiguous(), 2), "qkv": (w["qkv_gate"].contiguous(), 6),
        "pr": (torch.cat([w["pooler"], hi, lo], 0).contiguous(), 3)}
T = int(sys.argv[2]) if len(sys.argv) > 2 else 128
names = ["entry", "first", "mid", "loopend", "red0", "red1", "exit"]
for name, (m, split) in mats.items():
    N, K = m.shape
    pt = sub._pack_tiles(m)
    x = torch.randn(T, K, device='cuda').to(torch.bfloat16)
    o = torch.empty(T, N, device='cuda')
    for _ in range(3): ext.wgemm_cl(pt, x, o, N, split, 4)
    torch.cuda.synchronize()
    flush.sum(); torch.cuda.synchronize()
    ext.wgemm_cl(pt, x, o, N, split, 4); torch.cuda.synchronize()
    tr = ext.wgemm_cl_trace().view(-1, 8)
    ncta = split * (N // 128)
    tr = tr[:ncta]
    t0 = tr[:, 0].min().item()
    print(f"T={T} {name} split {split} ctas {ncta}  SMs used {len(set(tr[:, 7].tolist()))}")
    for j, nm in enumerate(names):
        v = sorted(((tr[:, j] - t0).float() / 1000).tolist())
        print(f"   {nm:8s} min {v[0]:6.2f}  p10 {v[len(v)//10]:6.2f}  med {v[len(v)//2]:6.2f}  p90 {v[len(v)*9//10]:6.2f}  max {v[-1]:6.2f} us")
