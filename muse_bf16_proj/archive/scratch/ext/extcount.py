import importlib.util, sys, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
src = open(sys.argv[1]).read()
# only the host part is needed: compress_bf16 and the escape lists
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
W = ref.generate_weights(ref.WEIGHTS_SEED)
for name in ('qkv_gate', 'o', 'pooler', 'unpooler'):
    comp = M.compress_bf16(W[name])
    r = comp["rows"]
    print(name, 'escapes', int(r.numel()), 'of', W[name].numel(), f'{r.numel() / W[name].numel():.2e}', 'base', comp["base"],
          'rows with >1 escape', int((torch.bincount(r.long().cpu()) > 1).sum()))
