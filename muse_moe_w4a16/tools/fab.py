"""Fused kernel per-warp cycle accounting (one cold call per shape)."""
import sys, importlib.util, fcntl
sys.path.insert(0, '/work/muse_moe_w4a16')
import torch, reference as ref
spec = importlib.util.spec_from_file_location('fmod', '/work/muse_moe_w4a16/fused1.py'); F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)
F.FEXTRA = ['-DFAB']
spec = importlib.util.spec_from_file_location('sub', '/work/muse_moe_w4a16/sub_v71.py'); V = importlib.util.module_from_spec(spec); spec.loader.exec_module(V)
dev = 'cuda'
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev)
st = V.prepare(w)
w2f = torch.empty((32, 32, 256, 8, 144), dtype=torch.uint8, device=dev)
for e in range(32):
    w2f[e] = F.repack_w2f(w['w2'][e], w['w2_sf'][e], V._e5m3, V._place)
y = torch.zeros((32 * 8 * 4096,), dtype=torch.float32, device=dev)
tcnt = torch.zeros((8,), dtype=torch.int32, device=dev)
m = F.fmodule()
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
nsm = 132
split = torch.tensor([int(round(i / nsm * (1 << 20))) for i in range(nsm)] + [1 << 20], dtype=torch.int32, device=dev)
flush = torch.empty(96 << 20, dtype=torch.float32, device=dev)
for bs in (1, 8):
    data = ref.generate_input(bs, 'ep8', 9000, device=dev)
    x = data['hidden_states']
    out = torch.empty((x.shape[0], 4096), dtype=torch.bfloat16, device=dev)
    for _ in range(2):
        m.fused_forward(x, data['topk_ids'], data['topk_weights'], 0, st['w1'], w2f, st['gs1'], st['gs2'], st['postw'], y, tcnt, split, out, st['grid'])
    torch.cuda.synchronize(); m.clear_fab(); flush.fill_(1.0); torch.cuda.synchronize()
    m.fused_forward(x, data['topk_ids'], data['topk_weights'], 0, st['w1'], w2f, st['gs1'], st['gs2'], st['postw'], y, tcnt, split, out, st['grid'])
    torch.cuda.synchronize()
    g = m.get_fab().view(132, 8, 8).double()
    n13 = g[:, :, 3].sum(); n2 = g[:, :, 6].sum()
    print(f'bs {bs}: W13 units/warp {n13/132/8:.1f}: wait {g[:,:,0].sum()/n13:.0f} mma {g[:,:,1].sum()/n13:.0f} post {g[:,:,2].sum()/n13:.0f} | '
          f'W2 slots/warp {n2/132/8:.1f}: wait {g[:,:,4].sum()/n2:.0f} mma+flush {g[:,:,5].sum()/n2:.0f} (flush {g[:,:,7].sum()/n2:.0f}) cycles', flush=True)
