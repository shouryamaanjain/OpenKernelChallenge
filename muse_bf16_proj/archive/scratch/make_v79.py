# v79 = v78 + router kernels from scratch/agent_router: rtws (m=128/256: hi + lo as one wgmma) and rrz (m=16/32:
# register-direct on escape-free 13-bit hi / lo units, canonical hi / lo split, lo zeros coded). Candidates
# ("rtws", MT, NC, KSPL, STG) and ("rrz", MT, CS, WK, P, OPT).
# usage: python3 scratch/make_v79.py <out_tmpl> <cands_file>; then python3 src/mk2.py <out_tmpl> sub_v79.py
import subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out, cands = sys.argv[1], sys.argv[2]
subprocess.run(['python3', root + 'scratch/make_v78.py', out, cands], check=True, cwd=root)
s = open(root + out).read()
def rep(old, new):
    global s
    assert s.count(old) == 1, old[:90]
    s = s.replace(old, new)
rep('@@OG_CU@@\n', '@@OG_CU@@\n@@RTWS_CU@@\n@@RRZ_CU@@\n')
rep('void og_run(', 'void rtws_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, int64_t MT, int64_t NC, int64_t KSPL, int64_t STG);\n'
    'void rrz_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P, int64_t base_hi, int64_t base_lo, int64_t WR);\n'
    'void og_run(')
rep('"rtc2_run", "rx_run", "og_run"]', '"rtc2_run", "rx_run", "og_run", "rtws_run", "rrz_run"]')
Z13_PY = '''

# 13-bit lossless hi / lo units for rrz (router, m=16/32): low bytes verbatim, exponent >> 1 nibble over a 16-value window
# (no escapes: the candidate is skipped if a matrix does not fit), lo nibble 0 codes an exact zero, sign bit planes
def _z13_lanes(t):
    N, K = t.shape
    rr = torch.arange(N).repeat_interleave(K)
    cc = torch.arange(K).repeat(N)
    ln, el = perm_lane_elem(rr, cc)
    u = torch.zeros(N // 16, K // 64, 32, 32, dtype=torch.int32)
    u[rr // 16, cc // 64, ln, el] = t.contiguous().view(torch.int16).cpu().flatten().int() & 0xFFFF
    return u


def _z13_planes(u, zero_code):
    E = (u >> 8) & 0x7F
    nzm = (u & 0x7FFF) != 0
    if not zero_code and not bool(nzm.all()):
        raise ValueError("z13: exact zero outside a zero-coded matrix")
    En = E[nzm]
    base = int(En.max()) - 15
    if int(En.min()) < base + (1 if zero_code else 0):
        raise ValueError("z13: exponent range wider than the window")
    L = (u & 0xFF).to(torch.uint8)
    S = ((u >> 15) & 1).long()
    nib = torch.where(nzm, E - base, torch.zeros_like(E)).long()
    li = (8 * torch.arange(4).view(4, 1) + torch.arange(4).view(1, 4)).flatten()
    Nb = (nib[..., li] | (nib[..., li + 4] << 4)).to(torch.uint8)
    ii = torch.arange(8).view(8, 1)
    bb = torch.arange(4).view(1, 4)
    G = (S[..., (4 * ii + bb).flatten()] << (8 * bb + ii).flatten()).sum(-1)
    G = torch.where(G >= 2 ** 31, G - 2 ** 32, G).to(torch.int32)
    return L, Nb, G, base


def pack_z13(hi, lo, CS, WK, WR=1, lo_zero_code=True, hi_zero_code=False):
    KU = 128 // CS // WK
    NU = 2 * KU
    parts = [_z13_planes(_z13_lanes(hi), hi_zero_code), _z13_planes(_z13_lanes(lo), lo_zero_code)]
    L = torch.stack([p[0] for p in parts], dim=2)
    Nb = torch.stack([p[1] for p in parts], dim=2)
    G = torch.stack([p[2] for p in parts], dim=2)
    L = L.view(16, CS, WK, KU, 2, 32, 2, 16).permute(0, 1, 2, 3, 4, 6, 5, 7)
    Nb = Nb.view(16, CS, WK, KU, 2, 1, 32, 16)
    units = torch.cat([L, Nb], dim=5).reshape(16 * CS * WK, NU * 1536)
    sg = G.view(16, CS, WK, KU, 2, 32).permute(0, 1, 2, 5, 3, 4).reshape(16 * CS * WK, 32 * NU).contiguous()
    blk = torch.cat([units, sg.view(torch.uint8)], dim=1)
    blk = blk.view(16 // WR, WR, CS, WK, NU * 1664).permute(0, 2, 3, 1, 4).reshape(16 * CS * WK, NU * 1664).contiguous()
    return blk.to(hi.device), parts[0][3], parts[1][3]

'''
rep('\ndef plan_rd(S, KB, WK, CS, rows, cols, hb, lb, WR=1):', Z13_PY + '\ndef plan_rd(S, KB, WK, CS, rows, cols, hb, lb, WR=1):')
rep('''    if ch[0] == "rtwp":''', '''    if ch[0] == "rtws":   # ("rtws", MT, NC, KSPL, STG)
        tk, rd = st["rtw_sync"][ch]
        ext.rtws_run(st[f"router_pk{ch[2]}"], st["router_empty"], x, out, tk, rd, ch[1], ch[2], ch[3], ch[4])
        return
    if ch[0] == "rrz":    # ("rrz", MT, CS, WK, P, OPT)
        u_, bh_, bl_ = st["plans"][("router", ch)]
        ext.rrz_run(u_, x, out, ch[1], ch[2], ch[3], ch[4] | (ch[5] << 8), bh_, bl_, 1)
        return
    if ch[0] == "rtwp":''')
rep('''            if ch[0] in ("rtw", "rtwp") and ch not in st.setdefault("rtw_sync", {}):''',
'''            if ch[0] == "rrz" and ("router", ch) not in st["plans"]:
                try:
                    st["plans"][("router", ch)] = pack_z13(hi, lo, ch[2], ch[3], 1, bool(ch[5] & 128))
                except (ValueError, AssertionError) as e:   # these weights do not fit the 13-bit window: skip
                    print(f"[tune] router {ch} skipped: {e}", flush=True)
            if ch[0] == "rtws" and f"router_pk{ch[2]}" not in st:
                NC_ = ch[2]
                st[f"router_pk{NC_}"] = torch.stack([hi.view(256 // NC_, NC_, 128, 64).permute(0, 2, 1, 3), lo.view(256 // NC_, NC_, 128, 64).permute(0, 2, 1, 3)], dim=2).contiguous().view(-1, 64).to(dev)
                st["router_empty"] = torch.empty(0, dtype=torch.bfloat16, device=dev)
            if ch[0] in ("rtw", "rtwp", "rtws") and ch not in st.setdefault("rtw_sync", {}):''')
rep('''                  if ch[0] == "wq":
                      assert not sliced''', '''                  if ch[0] == "wq":
                      assert not sliced
                      # known-unsafe shapes of the wq kernel: ring sizes not a multiple of KQ (a fast K phase can pass a
                      # stale mbarrier parity -> launch failure), UB=2 with KQ=4 (wrong results)
                      assert not (ch[7] > 1 and (ch[4] % ch[7] or ch[5] % ch[7])), "wq: ring % KQ"
                      assert not ((ch[6] % 20) >= 10 and (ch[6] % 20) // 10 == 1 and ch[7] > 1), "wq: UB2 + KQ > 1"''')
s = s.replace('Dense projections with losslessly compressed weights (v78)', 'Dense projections with losslessly compressed weights (v79)')
open(root + out, 'w').write(s)
print("v79: rtws / rrz router candidates")
