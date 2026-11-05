"""Quick correctness probe of one or more batch sizes (one seed each), with flushed prints."""
import sys, importlib.util, time, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
t0 = time.time(); st = sub.prepare(w); torch.cuda.synchronize(); print(f'prepare {time.time()-t0:.1f}s', flush=True)
for bs in [int(b) for b in sys.argv[2].split(',')]:
    d = ref.generate_input(bs=bs, sharding='ep8', seed=1000 + bs, device='cuda')
    ids = d['topk_ids']; loc = ids[ids < 32]; cnt = torch.bincount(loc.long(), minlength=32)
    print(f'bs {bs}: counts {sorted(cnt[cnt > 0].tolist(), reverse=True)}', flush=True)
    out = sub.kernel_fn(d, st); torch.cuda.synchronize()
    ok, msg = ref.check_implementation(d, out, w)
    print(f'bs {bs}: {"ok" if ok else "FAIL " + msg}', flush=True)
