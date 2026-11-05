"""DBG_B counters (sub_v127 -DMOE_TRACE -DMOE_IT2 -DDBG_B [+ -DDBG_B5]): per CTA, W2 runs the loader saw / warmed in
L1 (LTOUCH), the consumer warp 0's W2 count polls; with DBG_B5 the time warp 0 spends in load_b's W2 path (ready1 block,
loads + sentinel check) per call. usage: python tools/dbgb.py sub.py [extra flags]"""
import sys, importlib.util, fcntl, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sub.EXTRA_FLAGS = ['-DMOE_TRACE', '-DMOE_IT2', '-DDBG_B'] + sys.argv[2:]
sub.TRACE = True
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.empty(64 << 20, dtype=torch.float32, device='cuda')
mod = sub._module()
for bs in (1, 8, 16, 32, 128):
    acc = torch.zeros(6, dtype=torch.float64)
    for seed in range(4):
        d = ref.generate_input(bs=bs, sharding='ep8', seed=777 + seed, device='cuda')
        flush.fill_(1.0); torch.cuda.synchronize()
        sub.kernel_fn(d, st); torch.cuda.synchronize()
        tr = mod.get_trace().view(132, 128).cpu().long()
        acc += torch.stack([tr[:, 120], tr[:, 121], tr[:, 122], tr[:, 123], tr[:, 118], tr[:, 119]]).double().sum(1)
    calls = max(acc[3].item(), 1)
    print(f'bs {bs:3d}: per CTA: W2 runs seen by loader {acc[0] / 528:.2f}, warmed {acc[1] / 528:.2f} | consumer w0: count polls '
          f'{acc[2] / 528:.2f}, W2 load_b calls {acc[3] / 528:.2f} | per call: ready1 block {acc[4] * 16 / calls:.0f} ns, '
          f'loads + check {acc[5] * 16 / calls:.0f} ns', flush=True)
