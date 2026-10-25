import os, sys, importlib.util, torch
sys.path.insert(0, '/work/muse_bf16_proj')
exec(open('/work/muse_bf16_proj/scratch/rt2test.py').read().split("lk = open('/work/.gpu.lock'")[0])
x = ref.generate_input(32, 'router', seed=5)['x']
o = torch.empty((32, 256), dtype=torch.float32, device='cuda')
for rep in range(3):
    FL.sum()
    ext2.rt2_run(units, x, o, plans[(4, 32)], tick[60:61], ready[60 * 16:61 * 16], ch_['base'], cl_['base'], 32, 4, 32, nodbg)
torch.cuda.synchronize()
