import os, sys, importlib.util
sys.path.insert(0, '/work/muse_moe_w4a16')
import torch
import reference as ref
spec = importlib.util.spec_from_file_location('v338', '/work/muse_moe_w4a16/sub_v338.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
spec2 = importlib.util.spec_from_file_location('d8k', '/work/muse_moe_w4a16/dev/d8k/d8k.py')
d8 = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(d8)
dev = 'cuda'
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev)
own = m._own_prepare(w)
print('own ready', flush=True)
mod = d8.d8k_module(list(d8.D8K_FLAGS) + ['-DD8_WD'])
print('D8K (WD) built', flush=True)
s8 = d8.d8k_state(dev)
dbg = torch.zeros(132 * 16 * 4, dtype=torch.int32).pin_memory()
s8['dbgp'] = dbg.data_ptr()
bs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
for it in range(int(sys.argv[2]) if len(sys.argv) > 2 else 3):
    data = ref.generate_input(bs, 'ep8', 9100 + it, device=dev)
    out = torch.empty((bs, 4096), dtype=torch.bfloat16, device=dev)
    try:
        d8.d8k_run(mod, data, own, s8, out)
        torch.cuda.synchronize()
        ok, msg = ref.check_implementation(data, out, w)
        print('call', it, 'bs', bs, 'ok' if ok else 'BAD ' + msg, flush=True)
    except Exception as ex:
        print('EXC', type(ex).__name__, str(ex)[:200], flush=True)
        d = dbg.view(132, 16, 4)
        hits = (d[:, :, 3] == 1).nonzero().tolist()
        from collections import Counter
        cnt = Counter()
        for (b, wp) in hits:
            cnt[(int(d[b, wp, 0]), wp)] += 1
        print('watchdog hits (tag, warp): count', dict(cnt), flush=True)
        for (b, wp) in hits[:12]:
            print('  cta', b, 'warp', wp, 'tag', int(d[b, wp, 0]), 'lane', int(d[b, wp, 1]), 'extra', int(d[b, wp, 2]), flush=True)
        os._exit(1)
