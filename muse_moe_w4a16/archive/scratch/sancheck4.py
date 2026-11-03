import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
st = sub.prepare(w); torch.cuda.synchronize()
for i, t in enumerate(st["ext"]["w"]):
    if isinstance(t, torch.Tensor) and t.numel() > 0:
        a = t.data_ptr(); n = t.numel() * t.element_size()
        print(f"w[{i}] {a:#x} .. {a + n:#x} ({n / 2**20:.1f} MiB) dtype {t.dtype}", flush=True)
for k, t in st["ext"].items():
    if isinstance(t, torch.Tensor):
        print(f"ext[{k}] {t.data_ptr():#x} .. {t.data_ptr() + t.numel() * t.element_size():#x}", flush=True)
import os
for bs in (128, 256):
  d = ref.generate_input(bs=bs, sharding='ep8', seed=41001, device='cuda')
  o = sub.kernel_fn(d, st); torch.cuda.synchronize(); print('ran', bs, flush=True)
