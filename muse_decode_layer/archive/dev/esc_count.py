import sys, importlib.util, torch
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import run as H
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
spec = importlib.util.spec_from_file_location("lay", "/work/muse_decode_layer/sub_v363k.py"); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
router = w["router"].float(); hi = router.to(torch.bfloat16); lo = (router - hi.float()).to(torch.bfloat16)
for name, m in (("pr", torch.cat([w["pooler"], hi, lo], 0)), ("qkv", w["qkv_gate"]), ("o", w["o"]), ("unp", w["unpooler"])):
    c = L._ct_compress(m.contiguous())
    eo = c[1] if isinstance(c, (tuple, list)) else None
    print(name, tuple(m.shape), type(c), len(c) if isinstance(c, (tuple, list)) else '', [ (t.shape, t.dtype) for t in c if hasattr(t, 'shape')] if isinstance(c, (tuple, list)) else '')
