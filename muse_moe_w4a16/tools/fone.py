import sys, importlib.util
sys.path.insert(0, '/work/muse_moe_w4a16')
import torch, reference as ref
spec = importlib.util.spec_from_file_location('fmod', '/work/muse_moe_w4a16/fused1.py'); F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)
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
split, wsm = F.sm_split('cuda')
print('sm split: weights min %.1f max %.1f' % (min(x for x in wsm if x > 0), max(wsm)), flush=True)
data = ref.generate_input(int(sys.argv[1]) if len(sys.argv) > 1 else 1, 'ep8', 4242, device=dev)
x = data['hidden_states']
out = torch.empty((x.shape[0], 4096), dtype=torch.bfloat16, device=dev)
m.fused_forward(x, data['topk_ids'], data['topk_weights'], 0, st['w1'], w2f, st['gs1'], st['gs2'], st['postw'], y, tcnt, split, out, st['grid'])
torch.cuda.synchronize()
print(ref.check_implementation(data, out, w))
