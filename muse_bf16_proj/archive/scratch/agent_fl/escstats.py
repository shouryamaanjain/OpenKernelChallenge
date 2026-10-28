# escape counts per (CTA, warp) for fl assignments (warp w = sw WPS + kq takes k-blocks c WPS + kq of strip sw)
import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v91.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
W = ref.generate_weights(ref.WEIGHTS_SEED)
for layer in ("qkv_gate", "pooler", "o"):
    c = sub.compress_bf16(W[layer].contiguous())
    rows, cols = c["rows"].cpu(), c["cols"].cpu()
    S, KB = c["S"], c["KB"]
    print(layer, "S", S, "KB", KB, "escapes", rows.numel(), "rate %.2e" % (rows.numel() / (S * 16 * KB * 64)), "base", c["base"])
    for NW, SPC in ((16, 1), (16, 2), (16, 4), (8, 1), (8, 2), (8, 4)):
        WPS = NW // SPC
        if S % SPC or KB % WPS: continue
        strip = rows // 16; cta = strip // SPC; sw = strip % SPC; kb = cols // 64
        w = sw * WPS + kb % WPS
        gid = cta * NW + w
        cnt = torch.bincount(gid, minlength=(S // SPC) * NW)
        ccnt = torch.bincount(cta, minlength=S // SPC)
        print(f"  NW={NW} SPC={SPC}: max/warp {int(cnt.max())} hist {torch.bincount(cnt).tolist()[:14]} max/CTA {int(ccnt.max())}")
