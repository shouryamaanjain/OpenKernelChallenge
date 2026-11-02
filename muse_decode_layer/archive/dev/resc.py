import sys, importlib.util, torch
sys.path.insert(0, "/work/muse_decode_layer")
import reference as ref
spec = importlib.util.spec_from_file_location("L", "/work/muse_decode_layer/sub_v391.py")
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=7566792160692502263)
r = w["router"].float(); hi = r.to(torch.bfloat16); lo = (r - hi.float()).to(torch.bfloat16)
los = (lo.float() * 256).to(torch.bfloat16)
his = (hi.float() * 0.5).to(torch.bfloat16); los7 = (lo.float() * 128).to(torch.bfloat16)
los8 = (lo.float() * 256).to(torch.bfloat16)
for name, W in (("pool+hi/2+lo*128", torch.cat([w["pooler"], his, los7])), ("pool+hi/2+lo*256", torch.cat([w["pooler"], his, los8]))):
    comp = L._uk_compress_bf16(W.contiguous())
    rows, cols = comp["rows"].long().cpu(), comp["cols"].long().cpu()
    S, KB = comp["S"], comp["KB"]
    # WK=8 warps per strip, each a contiguous k range of KB/8 blocks
    strip, kb = rows // 16, cols // 64
    wk = (kb * 8) // KB
    key = strip * 8 + wk
    cnt = torch.bincount(key, minlength=S * 8)
    print(f"{name:16s} base {comp['base']} escapes {rows.numel()} rows-with-esc max/warp {int(cnt.max())} warps>16 {int((cnt > 16).sum())} by-row-range:",
          [int(((rows >= a) & (rows < b)).sum()) for a, b in ((0, 4096), (4096, 4352), (4352, 4608))] if W.shape[0] == 4608 else "")
