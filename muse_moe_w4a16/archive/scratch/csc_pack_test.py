import sys, torch, time
sys.path.insert(0, '/work/muse_moe_w4a16')
import importlib.util
spec = importlib.util.spec_from_file_location("v150par", "/work/muse_moe_w4a16/sub_v150par.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
from reference import generate_weights, WEIGHTS_SEED

CSC_EXC = 192
CSC_CAP = (CSC_EXC - 16) // 2
CSC_STAGE = 32768 + 2048 + CSC_EXC


def csc_pack(wr):
    """wr: uint8 [n_mt, 32, 1152] (old A-stage layout) -> (uint8 [n_mt, CSC_STAGE], ok)"""
    n_mt = wr.shape[0]
    dev = wr.device
    codes = wr[:, :, :1024].reshape(n_mt, 32768)
    sb = wr[:, :, 1024:].reshape(n_mt, 8, 4, 32, 4).to(torch.int32)  # [mt, warp, G', lane, k]
    inwin = (sb >= 0xE0) & (sb <= 0xEF)
    exc = ~inwin
    okrange = ((sb >= 0xC8) & (sb <= 0xF7))
    ok = bool(okrange.all())
    v = torch.where(inwin, sb - 0xE0, sb & 7)  # nibble
    # word A: byte k = v(G'0, k) | v(G'1, k) << 4; word B: G'2, G'3
    wa = (v[:, :, 0] | (v[:, :, 1] << 4))  # [mt, warp, lane, k]
    wb = (v[:, :, 2] | (v[:, :, 3] << 4))
    nib = torch.stack([wa, wb], dim=3).to(torch.uint8)  # [mt, warp, lane, 2 words, 4 bytes]
    nib = nib.reshape(n_mt, 2048)
    # exceptions: pos = lane*16 + G'*4 + k, value = byte - 0xC0
    lane = torch.arange(32, device=dev).view(1, 1, 1, 32, 1)
    G = torch.arange(4, device=dev).view(1, 1, 4, 1, 1)
    k = torch.arange(4, device=dev).view(1, 1, 1, 1, 4)
    pos = (lane * 16 + G * 4 + k).expand_as(sb)
    ent = pos | ((sb - 0xC0) << 9)
    cnt_w = exc.sum(dim=(2, 3, 4))  # [mt, warp]
    tot = cnt_w.sum(dim=1)
    ok = ok and bool((tot <= CSC_CAP).all())
    excb = torch.zeros((n_mt, CSC_EXC), dtype=torch.uint8, device=dev)
    starts = torch.zeros((n_mt, 9), dtype=torch.int64, device=dev)
    starts[:, 1:] = torch.cumsum(cnt_w, dim=1)
    excb[:, :9] = starts.clamp(max=255).to(torch.uint8)
    # entries sorted by warp (then by pos): gather per m-tile
    # flatten exceptions in order [mt, warp, G', lane, k] -> need order by warp then any: the mask order is warp-major already
    e_all = ent[exc]  # in [mt, warp, ...] order
    mt_idx = torch.nonzero(exc, as_tuple=True)[0]
    # index within the m-tile
    first = torch.zeros(n_mt + 1, dtype=torch.int64, device=dev)
    first[1:] = torch.cumsum(tot, 0)
    idx_in = torch.arange(e_all.numel(), device=dev) - first[mt_idx]
    keep = idx_in < CSC_CAP
    e16 = e_all[keep].to(torch.int32)
    off = 16 + 2 * idx_in[keep]
    excb[mt_idx[keep], off] = (e16 & 0xFF).to(torch.uint8)
    excb[mt_idx[keep], off + 1] = (e16 >> 8).to(torch.uint8)
    out = torch.cat([codes, nib, excb], dim=1).contiguous()
    return out, ok, cnt_w


def csc_unpack(cs):
    """inverse (reference model of the kernel's decode): -> scale bytes [n_mt, 32 granules, 128]"""
    n_mt = cs.shape[0]
    nib = cs[:, 32768:34816].view(n_mt, 8, 32, 2, 4).to(torch.int32)  # [mt, warp, lane, word, byte]
    lo = (nib & 0xF) | 0xE0
    hi = ((nib >> 4) & 0xF) | 0xE0
    # G'0 = lo of word A, G'1 = hi of word A, G'2 = lo of word B, G'3 = hi of word B
    sv = torch.stack([lo[:, :, :, 0], hi[:, :, :, 0], lo[:, :, :, 1], hi[:, :, :, 1]], dim=3)  # [mt, warp, lane, G', k]
    sv = sv.reshape(n_mt, 8, 32 * 16).clone()
    hdr = cs[:, 34816:34816 + 9].to(torch.int64)
    ent = cs[:, 34816 + 16:34816 + CSC_EXC].view(n_mt, -1, 2).to(torch.int32)
    ent = ent[:, :, 0] | (ent[:, :, 1] << 8)
    for mt in range(n_mt):
        for w in range(8):
            for i in range(int(hdr[mt, w]), int(hdr[mt, w + 1])):
                e = int(ent[mt, i])
                sv[mt, w, e & 511] = 0xC0 + (e >> 9)
    sv = sv.view(n_mt, 8, 32, 4, 4).permute(0, 1, 3, 2, 4).reshape(n_mt, 32, 128)  # [mt, granule 4w+G', lane*4+k]
    return sv


torch.manual_seed(0)
W = generate_weights(WEIGHTS_SEED, device="cuda")
I = 4096
dev = "cuda"
ar8 = torch.arange(8, device=dev)
mt1 = torch.arange(512, device=dev).view(512, 1)
rows13 = torch.cat([8 * mt1 + ar8, I + 8 * mt1 + ar8], dim=1)
rows2 = 16 * torch.arange(256, device=dev).view(256, 1) + torch.arange(16, device=dev)
tot_exc = []
allok = True
t0 = time.time()
for e in range(32):
    for (w, sf, rows) in ((W["w13"][e], W["w13_sf"][e], rows13), (W["w2"][e], W["w2_sf"][e], rows2)):
        wr = m._repack(w, sf, rows)
        cs, ok, cnt_w = csc_pack(wr)
        allok &= ok
        tot = cnt_w.sum(1)
        tot_exc.append((int(tot.max()), float(tot.float().mean()), int(cnt_w.max())))
        if e < 2:
            sv = csc_unpack(cs[:64])
            ref = wr[:64, :, 1024:].to(torch.int32)
            assert torch.equal(sv, ref), "mismatch"
            assert torch.equal(cs[:, :32768].view(-1, 32, 1024), wr[:, :, :1024]), "codes"
print("allok", allok, "time", time.time() - t0)
print("max exceptions per stage", max(t[0] for t in tot_exc), "mean", sum(t[1] for t in tot_exc) / len(tot_exc),
      "max per warp", max(t[2] for t in tot_exc), "cap", CSC_CAP)
