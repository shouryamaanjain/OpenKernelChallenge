# agent_router2 integration: <base generator> + the src/rq.cu router kernels as tuner candidates.
#   ("rqf", NW, RPC)                      m = 1: FP32 W, CTA = RPC whole rows (no cluster), src/rq.cu f32k
#   ("rqz1", NW, HZC)                     m = 1: 13-bit hi / lo lane runs (pack_z1), FMA path, z1k
#   ("rqzc", MT, CS, WK, P, OPT, WR, MINB) m <= 8 MT: rrz with explicit min blocks per SM (all clusters in one wave), zck
#   ("rqzs", MT, MH, CS, WK, P, OPT, MINB) m <= 8 MH: swapped operands on 8-row strips (pack_zs), zsk
# Every rq configuration used by CANDS must be in src/rq.cu's default RQ_*_LIST.
# usage (as GEN for make_from_cands.py): GEN=agent_router2/make_rq.py python3 scratch/make_from_cands.py vNN cands.txt
#        env RQ_BASE: the generator this one extends (default make_v86.py)
import os, subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out, cands = sys.argv[1], sys.argv[2]
base = os.environ.get('RQ_BASE', 'make_v86.py')
subprocess.run(['python3', root + 'scratch/' + base, out, cands], check=True, cwd=root)
s = open(root + out).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, old[:90]
    s = s.replace(old, new)


rep('@@RRZ_CU@@\n', '@@RRZ_CU@@\n@@RQ_CU@@\n')
rep('void og_run(', 'void rq_f32_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NW, int64_t RPC);\n'
    'void rq_z1_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NW, int64_t HZC, int64_t base_hi, int64_t base_lo);\n'
    'void rq_zc_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P, int64_t OPT, int64_t WR, int64_t MINB, int64_t base_hi, int64_t base_lo);\n'
    'void rq_zs_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t MH, int64_t CS, int64_t WK, int64_t P, int64_t OPT, int64_t MINB, int64_t base_hi, int64_t base_lo);\n'
    'void og_run(')
rep('"rtws_run", "rrz_run"', '"rtws_run", "rrz_run", "rq_f32_run", "rq_z1_run", "rq_zc_run", "rq_zs_run"')
RQ_PY = '''

# src/rq.cu host packing (scratch/agent_router2/rq_host.py)
def pack_f32(w, NW, RPC):
    """f32k: W FP32 [256, 8192] -> [256 / RPC][RPC][KL / 4][NW][32] float4 (lane (w, l) covers k in [(32 w + l) KL, + KL))."""
    KL = 8192 // (32 * NW)
    return w.contiguous().view(256 // RPC, RPC, NW, 32, KL // 4, 4).permute(0, 1, 4, 2, 3, 5).contiguous()


def _rq_fields(t, zero_code):
    u = t.contiguous().view(torch.int16).int() & 0xFFFF
    E = (u >> 8) & 0x7F
    nz = (u & 0x7FFF) != 0
    if not zero_code and not bool(nz.all()):
        raise ValueError("13-bit: exact zero in a matrix without the zero code")
    En = E[nz]
    base = int(En.max()) - 15
    if int(En.min()) < base + (1 if zero_code else 0):
        raise ValueError("13-bit: exponent range wider than the window")
    return u & 0xFF, torch.where(nz, E - base, torch.zeros_like(E)), (u >> 15) & 1, base


def split_nz(r):
    """FP32 router W -> a BF16 hi + lo pair with no zeros in either (so both 13-bit windows keep all 16 exponent
    values): SGLang's split hi = bf16(w), lo = bf16(w - hi), except where lo == 0 (w exactly a bf16 value: hi' = the
    next bf16 toward zero, lo' = hi - hi', a power of two) or w == 0 (hi' = s, lo' = -s). hi' + lo' == w exactly there."""
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    hu = hi.view(torch.int16).int() & 0xFFFF
    rz = r == 0
    m = (lo.float() == 0) & ~rz
    hu2 = torch.where(m, hu - 1, hu)
    hu2 = torch.where(hu2 >= 32768, hu2 - 65536, hu2).to(torch.int16)
    hi2 = hu2.view(torch.bfloat16)
    lo2 = torch.where(m, (hi.float() - hi2.float()).to(torch.bfloat16), lo)
    if bool(rz.any()):   # s: a power of two inside both windows (below hi's top by 13 binades, near lo's top)
        e_hi = (hu[~rz] >> 7) & 0xFF
        s = 2.0 ** (int(e_hi.max()) - 127 - 13)
        hi2 = torch.where(rz, torch.full_like(hi2, s), hi2)
        lo2 = torch.where(rz, torch.full_like(lo2, -s), lo2)
    chg = m | rz
    assert bool((hi2.float()[chg] + lo2.float()[chg] == r[chg]).all()), "split_nz: inexact"
    assert not bool(((hi2.float() == 0) | (lo2.float() == 0)).any()), "split_nz: zeros left"
    return hi2, lo2


def pack_z1(hi, lo, NW, hzc=False, lzc=True):
    """z1k: per row [L hi planes][L lo planes][nibble planes][sign words] (see src/rq.cu) -> (uint8 [256, 26624], bases)."""
    KL = 8192 // (32 * NW)
    NL, NLN = KL // 16, NW * 32
    Lh, Nh, Sh, bh = _rq_fields(hi, hzc)
    Ll, Nl, Sl, bl = _rq_fields(lo, lzc)
    lpl = lambda L: L.view(256, NLN, NL, 16).permute(0, 2, 1, 3)

    def nbytes(N):
        N = N.view(256, NLN, KL // 8, 2, 4)
        return (N[..., 0, :] | (N[..., 1, :] << 4)).reshape(256, NLN, KL // 2)

    def sword(S, off):
        S = S.view(256, NLN, KL // 4, 4).long()
        q = torch.arange(KL // 4, device=S.device).view(1, 1, -1, 1)
        b = torch.arange(4, device=S.device).view(1, 1, 1, -1)
        return (S << (8 * b + q + off)).sum(dim=(2, 3))
    parts = [lpl(Lh).reshape(256, -1), lpl(Ll).reshape(256, -1)]
    if NL == 1:
        parts.append(torch.cat([nbytes(Nh), nbytes(Nl)], dim=2).reshape(256, -1))
        sw = sword(Sh, 0) | sword(Sl, 4)
        sbytes = torch.stack([(sw >> (8 * i)) & 0xFF for i in range(4)], dim=2).reshape(256, -1)
    else:
        parts += [nbytes(Nh).reshape(256, -1), nbytes(Nl).reshape(256, -1)]
        sh, sl = sword(Sh, 0), sword(Sl, 0)
        sbytes = torch.stack([(s_ >> (8 * i)) & 0xFF for s_ in (sh, sl) for i in range(4)], dim=2).reshape(256, -1)
    blk = torch.cat([p_.to(torch.int32) for p_ in parts] + [sbytes.to(torch.int32)], dim=1).to(torch.uint8)
    assert blk.shape[1] == 26624
    return blk.contiguous(), bh, bl


def pack_zs(hi, lo, CS, WK, hzc=False):
    """zsk: CTA (8-row strip, rank) -> warp -> KU k-blocks; per k-block [L hi | L lo | nibbles] (32 lanes x 16 B; lane
    4g + c = row g, k in [64 kb + 16 c, + 16)), then the warp's [32 lanes][KU] sign words."""
    KU = 128 // CS // WK
    Lh, Nh, Sh, bh = _rq_fields(hi, hzc)
    Ll, Nl, Sl, bl = _rq_fields(lo, True)
    lanes = lambda t: t.view(32, 8, 128, 4, 16).permute(0, 2, 1, 3, 4).reshape(32, 128, 32, 16)

    def nbytes(N):
        N = N.view(32, 128, 32, 2, 2, 4)
        return (N[..., 0, :] | (N[..., 1, :] << 4)).reshape(32, 128, 32, 8)

    def sword(S, off):
        S = S.view(32, 128, 32, 4, 4).long()
        q = torch.arange(4, device=S.device).view(1, 1, 1, -1, 1)
        b = torch.arange(4, device=S.device).view(1, 1, 1, 1, -1)
        return (S << (8 * b + q + off)).sum(dim=(3, 4))
    Lh, Ll, Nh, Nl, Sh, Sl = lanes(Lh), lanes(Ll), lanes(Nh), lanes(Nl), lanes(Sh), lanes(Sl)
    unit = torch.stack([Lh, Ll, torch.cat([nbytes(Nh), nbytes(Nl)], dim=3)], dim=2).view(32, CS, WK, KU, 1536).to(torch.int32)
    sw = (sword(Sh, 0) | sword(Sl, 4)).view(32, CS, WK, KU, 32).permute(0, 1, 2, 4, 3)
    sbytes = torch.stack([(sw >> (8 * i)) & 0xFF for i in range(4)], dim=-1).reshape(32, CS, WK, KU * 128)
    blk = torch.cat([unit.reshape(32, CS, WK, KU * 1536), sbytes.to(torch.int32)], dim=3).to(torch.uint8)
    return blk.reshape(32 * CS * WK, KU * 1664).contiguous(), bh, bl

'''
rep('\ndef plan_rd(S, KB, WK, CS, rows, cols, hb, lb, WR=1):', RQ_PY + '\ndef plan_rd(S, KB, WK, CS, rows, cols, hb, lb, WR=1):')
rep('''    if ch[0] == "rrz":    # ("rrz", MT, CS, WK, P, OPT)''', '''    if ch[0] == "rqf":    # ("rqf", NW, RPC): m = 1, FP32 W, CTA = RPC whole rows, no cluster (src/rq.cu f32k)
        ext.rq_f32_run(st[f"router_rqf_{ch[1]}_{ch[2]}"], x, out, ch[1], ch[2])
        return
    if ch[0] == "rqz1":   # ("rqz1", NW, HZC): m = 1, 13-bit hi / lo lane runs, FMA (z1k)
        u_, bh_, bl_ = st["plans"][("router", ch)]
        ext.rq_z1_run(u_, x, out, ch[1], ch[2], bh_, bl_)
        return
    if ch[0] == "rqzc":   # ("rqzc", MT, CS, WK, P, OPT, WR, MINB): rrz with min blocks per SM (zck)
        u_, bh_, bl_ = st["plans"][("router", ch)]
        ext.rq_zc_run(u_, x, out, ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7], bh_, bl_)
        return
    if ch[0] == "rqzs":   # ("rqzs", MT, MH, CS, WK, P, OPT, MINB): swapped operands, 8-row strips (zsk)
        u_, bh_, bl_ = st["plans"][("router", ch)]
        ext.rq_zs_run(u_, x, out, ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7], bh_, bl_)
        return
    if ch[0] == "rrz":    # ("rrz", MT, CS, WK, P, OPT)''')
rep('''            if ch[0] == "rrz" and ("router", ch) not in st["plans"]:''', '''            if ch[0] == "rqf" and f"router_rqf_{ch[1]}_{ch[2]}" not in st:
                st[f"router_rqf_{ch[1]}_{ch[2]}"] = pack_f32(r, ch[1], ch[2])
            if ch[0] in ("rqz1", "rqzc", "rqzs") and ("router", ch) not in st["plans"]:
                try:   # 13-bit window check fails -> the candidate is skipped (the tuner falls back to the others)
                    nz_ = (ch[0] == "rqz1" and ch[2] & 4) or (ch[0] == "rqzc" and not ch[5] & (64 | 128 | 8192))
                    if nz_ and "router_nz" not in st:   # zero-free split for the candidates without zero codes
                        st["router_nz"] = split_nz(r)
                    hn_, ln_ = st["router_nz"] if nz_ else (hi, lo)
                    if ch[0] == "rqz1":
                        st["plans"][("router", ch)] = pack_z1(hn_, ln_, ch[1], bool(ch[2] & 1), not nz_)
                    elif ch[0] == "rqzc":
                        st["plans"][("router", ch)] = pack_z13(hn_, ln_, ch[2], ch[3], ch[6], not nz_, bool(ch[5] & 8192))
                    else:
                        st["plans"][("router", ch)] = pack_zs(hi, lo, ch[3], ch[4], bool(ch[6] & 8192))
                except (ValueError, AssertionError) as e:
                    print(f"[tune] router {ch} skipped: {e}", flush=True)
            if ch[0] == "rrz" and ("router", ch) not in st["plans"]:''')
open(root + out, 'w').write(s)
print("rq: router m <= 32 candidates (rqf / rqz1 / rqzc / rqzs)")
