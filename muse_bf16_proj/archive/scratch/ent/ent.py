import sys, math, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
W = ref.generate_weights(ref.WEIGHTS_SEED)
def H(t, nbins):
    c = torch.bincount(t.flatten().long(), minlength=nbins).double()
    p = c[c > 0] / c.sum()
    return float(-(p * p.log2()).sum())
for name, w in W.items():
    if w.dtype == torch.bfloat16:
        u = w.view(torch.int16).to(torch.int32) & 0xFFFF
        hb, lb = u >> 8, u & 0xFF
        e = (u >> 7) & 0xFF
        print(f"{name:9s} H16 {H(u, 65536):.3f}  H(hb) {H(hb,256):.3f} H(lb) {H(lb,256):.3f} H(exp) {H(e,256):.3f}  H(hb&7f) {H(hb&0x7f,128):.3f}")
    else:
        hi = w.to(torch.bfloat16); lo = (w - hi.float()).to(torch.bfloat16)
        uh = hi.view(torch.int16).to(torch.int32) & 0xFFFF; ul = lo.view(torch.int16).to(torch.int32) & 0xFFFF
        eh = (uh >> 7) & 0xFF; el = (ul >> 7) & 0xFF
        d = (eh - el + 64).clamp(0, 255)
        print(f"{name:9s} H(hi16) {H(uh,65536):.3f} H(lo16) {H(ul,65536):.3f} H(exp hi) {H(eh,256):.3f} H(exp lo) {H(el,256):.3f} H(eh-el) {H(d,256):.3f}")
        u32 = w.view(torch.int32)
        e32 = (u32 >> 23) & 0xFF
        print(f"          fp32: H(exp) {H(e32,256):.3f} -> ~{1+23+H(e32,256):.2f} bits; hi+lo ~ {16+16 - 8 + H(eh,256) + H(d,256) - 0:.2f}?")
