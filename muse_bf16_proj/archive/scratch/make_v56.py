# v56 = v55 + rd escape records compacted to 16 per warp (RD_ESR); v55 = v54 - rtc + ol (uncompressed swap-AB all-at-t=0 wgmma) for o m=16/32; v54 = v53 + no-order-point rd candidates for pooler m=1/8/16, unpooler m=16; v53 = v52 with candidates pinned from 4 H200 tuner runs (scratch/tune_agg.py), sk18 dropped; v52 = v51 + m=128 wq 64-row K-phase routes; v51 = v50 + o/qkv rd candidates, tuner 45 reps; v50 = v47 + rd with a compile-time unit count (D9 bit 5) and escape-first, RD_ER4 for rd only; v49 = v48 + all-at-t=0 rd routes for o m=1/8 and unpooler m<=8; v48 = v47 + compact 4-byte rd escape records (RD_ER4); v47 = v46 + per-warp cp.async W (WC, DPX >= 20) wq routes + plane-major rrt units; v46 = v45 + (a) wq K-phase routes for m = 16 / 32 (4 consumer warpgroups on alternate k-blocks, stream-ordered W),
# (b) rrt router at m = 8 / 16 (routertail-like: 16-way cluster split, per-warp contiguous hi+lo, 2 MMA chains,
# 4 owner ranks). CANDS from scratch/make_v46.py's PIN (H200 probe29 + local tests).
import sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out_name = sys.argv[1] if len(sys.argv) > 1 else 'src/sub56_tmpl.py'
cands_file = sys.argv[2] if len(sys.argv) > 2 else 'scratch/v56_cands.txt'
s = open(root + 'src/sub45_tmpl.py').read()
s = s.replace('load_inline("muse_proj_v45"', 'load_inline("muse_proj_v56"').replace('(v45).', '(v56).')
def rep(old, new, count=1):
    global s
    assert s.count(old) >= 1, old[:80]
    s = s.replace(old, new, count)
# C++ declaration + exported function
rep('void rrb_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK);\n',
    'void rrb_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK);\n'
    'void rrt_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P);\n')
rep('"rrb_run", "wq_run"', '"rrb_run", "rrt_run", "wq_run"')
# stream-ordered wq units
rep('def wg_units(units, NWG):', '''def wq_stream(un, KB, CL):
    """wg_units [RG, KB, 4 NWG, 1536] -> stream order [KBmax, RG * CL, 4 NWG * 1536]: step j holds k-block
    kb0(rank) + j of every (row group, K rank), so the whole grid reads one contiguous span per step."""
    RG = un.shape[0]; WB = un.shape[2] * un.shape[3]; u3 = un.reshape(RG, KB, WB)
    KBm = max(((kp + 1) * KB) // CL - (kp * KB) // CL for kp in range(CL))
    st_ = torch.zeros((KBm, RG * CL, WB), dtype=un.dtype, device=un.device)
    for kp in range(CL):
        kb0, kb1 = (kp * KB) // CL, ((kp + 1) * KB) // CL
        st_[:kb1 - kb0, kp::CL] = u3[:, kb0:kb1].permute(1, 0, 2)
    return st_.contiguous()


def wg_units(units, NWG):''')
# wq dispatch: optional stream order flag ch[8]
rep('''        ext.wq_run(st[f"{layer}_wqu{ch[2]}"], x, out, st["plans"][(layer, ch)], st[layer + "_KB"], st[layer + "_base"],
                   ch[1], ch[2], ch[3], ch[4], ch[5], st["nodbg"], (ch[6] << 16) | (ch[7] << 20))''',
    '''        so = ch[8] if len(ch) > 8 else 0
        ext.wq_run(st[f"{layer}_wqu{ch[2]}" + (f"_so{ch[3]}" if so else "")], x, out, st["plans"][(layer, ch)], st[layer + "_KB"],
                   st[layer + "_base"], ch[1], ch[2], ch[3], ch[4], ch[5], st["nodbg"],
                   ((ch[6] % 20) << 16) | (ch[7] << 20) | (so << 24) | ((ch[6] // 20) << 25))''')
rep('''                        if f"{name}_wqu{ch[2]}" not in st:
                            st[f"{name}_wqu{ch[2]}"] = wg_units(st[name + "_nunits"], ch[2])''',
    '''                        if f"{name}_wqu{ch[2]}" not in st:
                            st[f"{name}_wqu{ch[2]}"] = wg_units(st[name + "_nunits"], ch[2])
                        if len(ch) > 8 and ch[8] and f"{name}_wqu{ch[2]}_so{ch[3]}" not in st:
                            st[f"{name}_wqu{ch[2]}_so{ch[3]}"] = wq_stream(st[f"{name}_wqu{ch[2]}"], KB, ch[3])''')
# rrt dispatch + units
rep('''    if ch[0] == "rrb":''', '''    if ch[0] == "rrt":
        mt = 1 if m <= 8 else 2 if m <= 16 else 4
        ext.rrt_run(st[f"router_rrtu_{ch[1]}_{ch[2]}"], x, out, mt, ch[1], ch[2], ch[3])
        return
    if ch[0] == "rrb":''')
rep('''            if ch[0] == "rrb" and f"router_rrbu_{ch[1]}_{ch[2]}" not in st:''',
    '''            if ch[0] == "rrt" and f"router_rrtu_{ch[1]}_{ch[2]}" not in st:
                CS_, WK_ = ch[1], ch[2]
                KU_ = 128 // CS_ // WK_
                if "router_bunits" not in st:
                    st["router_bunits"] = torch.stack([bf16_units(hi), bf16_units(lo)], dim=2).reshape(16, 256, 2048).to(dev)
                st[f"router_rrtu_{CS_}_{WK_}"] = st["router_bunits"].view(16, CS_, WK_, 2 * KU_, 32, 4, 16).permute(0, 1, 2, 3, 5, 4, 6).reshape(16 * CS_ * WK_, 2 * KU_, 2048).contiguous()   # plane-major
            if ch[0] == "rrb" and f"router_rrbu_{ch[1]}_{ch[2]}" not in st:''')
# rd / sk15 / sk16 / mk: compact escape records (word0 only; mke copies only its 160 B of linked records)
rep('"-DMK_MORE", "-DRD_MORE", "-DD9_LAYOUT"]', '"-DMK_MORE", "-DRD_MORE", "-DD9_LAYOUT", "-DRD_ER4", "-DRD_KUC", "-DRD_SMALLM", "-DRD_ESR=16"]')
rep("""                    st["plans"][key] = plan_rd(Sl, KB, WK_, CS_, r_, c_, h_, l_).to(dev)""",
    """                    st["plans"][key] = plan_rd(Sl, KB, WK_, CS_, r_, c_, h_, l_)[:, :, 0].contiguous().to(dev)   # RD_ER4: word0 only""")
PIN = open(root + cands_file).read()
i = s.index('CANDS = {')
j = s.index('\n}\n', i) + 3
s = s[:i] + PIN + s[j:]
open(root + out_name, 'w').write(s)
print("wrote", out_name)
# tuner: 45 alternating reps per candidate (was 15)
s = open(root + out_name).read()
assert s.count('def _time(graphs, reps=15):') == 1
s = s.replace('def _time(graphs, reps=15):', 'def _time(graphs, reps=45):')
open(root + out_name, 'w').write(s)
print("tuner reps 45")
# rd with WR strips per CTA (code bits 11-12, src/rd.cu RDX list): WR-aware stream-order units and escape records
s = open(root + out_name).read()
def rep2(old, new):
    global s
    assert s.count(old) == 1, old[:90]
    s = s.replace(old, new)
rep2('''def plan_rd(S, KB, WK, CS, rows, cols, hb, lb):
    """rd: CTA strip * CS + rank (rank: k-blocks [rank KB // CS, ..)); warp w: units [w KBc // WK, ..) of that range."""''',
'''def plan_rd(S, KB, WK, CS, rows, cols, hb, lb, WR=1):
    """rd: CTA (strip // WR) * CS + rank (rank: k-blocks [rank KB // CS, ..)); warp wk WR + strip % WR: units
    [wk KBc // WK, ..) of that range."""''')
rep2('''    n = loc - (w * KBc) // WK
    return _records(strip * CS + rank, w, n, rows, cols, hb, lb, S * CS, WK)''',
'''    n = loc - (w * KBc) // WK
    return _records((strip // WR) * CS + rank, w * WR + strip % WR, n, rows, cols, hb, lb, (S // WR) * CS, WK * WR)''')
rep2('''        ext.rd_run(st[f"{layer}_rdu_{ch[3]}_{ch[4]}" + ("_s" if sliced else "") + ("_d9" if d9 else "")], x, out, esc, KB, base, ch[1], ch[2], ch[3], ch[4], 1, d9)''',
'''        wr = 1 << ((d9 >> 11) & 3)
        ext.rd_run(st[f"{layer}_rdu_{ch[3]}_{ch[4]}_{wr}" + ("_s" if sliced else "")], x, out, esc, KB, base, ch[1], ch[2], ch[3], ch[4], 1, d9)''')
rep2('''                    uk = f"{name}_rdu_{WK_}_{CS_}" + ("_s" if sliced else "")
                    if uk not in st:
                        st[uk] = comp["units"][:Sl].view(Sl, CS_, WK_, KU_, 1536).permute(3, 0, 1, 2, 4).reshape(KU_, Sl * CS_ * WK_, 1536).contiguous()
                    if len(ch) > 5 and ch[5] and uk + "_d9" not in st:
                        st[uk + "_d9"] = units_d9(st[uk])
                    st["plans"][key] = plan_rd(Sl, KB, WK_, CS_, r_, c_, h_, l_)[:, :, 0].contiguous().to(dev)   # RD_ER4: word0 only''',
'''                    WR_ = 1 << (((ch[5] if len(ch) > 5 else 0) >> 11) & 3)
                    assert Sl % WR_ == 0
                    uk = f"{name}_rdu_{WK_}_{CS_}_{WR_}" + ("_s" if sliced else "")
                    if uk not in st:   # global warp ((strip group CS + rank) WK + wk) WR + wr holds strip group WR + wr
                        st[uk] = comp["units"][:Sl].view(Sl // WR_, WR_, CS_, WK_, KU_, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU_, Sl * CS_ * WK_, 1536).contiguous()
                    st["plans"][key] = plan_rd(Sl, KB, WK_, CS_, r_, c_, h_, l_, WR_)[:, :, 0].contiguous().to(dev)   # RD_ER4: word0 only''')
open(root + out_name, 'w').write(s)
print("rd WR-aware host code")
# ol (src/ol_body.cu -> src/ol.cu): uncompressed swap-AB wgmma, all k-blocks at t = 0, for o at m <= 32
s = open(root + out_name).read()
def rep3(old, new):
    global s
    assert s.count(old) == 1, old[:90]
    s = s.replace(old, new)
rep3('@@WQ_CU@@\n"""', '@@WQ_CU@@\n@@OL_CU@@\n"""')
rep3('void rtw_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready,',
     'void ol_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NT);\n'
     'void rtw_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready,')
rep3('"wq_run", "wq_maxclusters"]', '"wq_run", "wq_maxclusters", "ol_run"]')
rep3("""    if ch[0] == "cublas":
        torch.mm(x, st[layer][:n].t(), out=out)
        return""", """    if ch[0] == "cublas":
        torch.mm(x, st[layer][:n].t(), out=out)
        return
    if ch[0] == "ol":
        ext.ol_run(st[layer], x, out, ch[1])
        return""")
open(root + out_name, 'w').write(s)
print("ol candidate")
# rtwp: rtw on hi/lo packed [256 / NC][128 kb][2][NC][64] (each stage's W = one contiguous TMA)
s = open(root + out_name).read()
rep3('''            if ch[0] == "rtw" and ch not in st.setdefault("rtw_sync", {}):
                # per-configuration call counters (one per CTA) and tile epochs
                st["rtw_sync"][ch] = (torch.zeros(4096, dtype=torch.int32, device=dev), torch.zeros(1024, dtype=torch.int32, device=dev))''',
'''            if ch[0] in ("rtw", "rtwp") and ch not in st.setdefault("rtw_sync", {}):
                # per-configuration call counters (one per CTA) and tile epochs
                st["rtw_sync"][ch] = (torch.zeros(4096, dtype=torch.int32, device=dev), torch.zeros(1024, dtype=torch.int32, device=dev))
            if ch[0] == "rtwp" and f"router_pk{ch[2]}" not in st:
                NC_ = ch[2]
                st[f"router_pk{NC_}"] = torch.stack([hi.view(256 // NC_, NC_, 128, 64).permute(0, 2, 1, 3), lo.view(256 // NC_, NC_, 128, 64).permute(0, 2, 1, 3)], dim=2).contiguous().view(-1, 64).to(dev)
                st["router_empty"] = torch.empty(0, dtype=torch.bfloat16, device=dev)''')
rep3('''    if ch[0] == "rtw":''', '''    if ch[0] == "rtwp":
        tk, rd = st["rtw_sync"][ch]
        ext.rtw_run(st[f"router_pk{ch[2]}"], st["router_empty"], x, out, tk, rd, ch[1], ch[2], ch[3], ch[4])
        return
    if ch[0] == "rtw":''')
open(root + out_name, 'w').write(s)
print("rtwp router candidate")
# compact rd escape records: RD_ESR = 16 slots per warp (plans keep 32 then drop the always-empty tail; asserted)
s = open(root + out_name).read()
rep3("""                    st["plans"][key] = plan_rd(Sl, KB, WK_, CS_, r_, c_, h_, l_, WR_)[:, :, 0].contiguous().to(dev)   # RD_ER4: word0 only""",
"""                    pr_ = plan_rd(Sl, KB, WK_, CS_, r_, c_, h_, l_, WR_)[:, :, 0]
                    assert bool((pr_[:, 16:] == -1).all()), "rd: more than 16 escape records in a warp"
                    st["plans"][key] = pr_[:, :16].contiguous().to(dev)   # RD_ER4 + RD_ESR=16: word0, 16 slots per warp""")
open(root + out_name, 'w').write(s)
print("rd compact records")
# rrc: router on 12-bit compressed hi / lo units (src/rrc.cu, post-loop escape MMAs: -DRRC_POST)
s = open(root + out_name).read()
rep3('@@OL_CU@@\n"""', '@@OL_CU@@\n@@RRC_CU@@\n"""')
rep3('void ol_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NT);',
     'void ol_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NT);\n'
     'void rrc_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t base_hi, int64_t base_lo, int64_t MT, int64_t CS, int64_t WK, int64_t P);')
rep3('"wq_run", "wq_maxclusters", "ol_run"]', '"wq_run", "wq_maxclusters", "ol_run", "rrc_run"]')
rep3('"-DRD_ESR=16"]', '"-DRD_ESR=16", "-DRRC_POST"]')
rep3('''    if ch[0] == "rrt":''', '''    if ch[0] == "rrc":
        mt = 1 if m <= 8 else 2 if m <= 16 else 4
        hb_, lb_ = st["router_rrc_bases"]
        ext.rrc_run(st[f"router_rrcu_{ch[1]}_{ch[2]}"], x, out, st["plans"][("router", ch)], hb_, lb_, mt, ch[1], ch[2], ch[3])
        return
    if ch[0] == "rrt":''')
rep3('''            if ch[0] == "rrt" and f"router_rrtu_{ch[1]}_{ch[2]}" not in st:''', '''            if ch[0] == "rrc" and ("router", ch) not in st["plans"]:
                try:   # 12-bit hi / lo units of the router (ch_ / cl_ above), per-warp records (16 slots)
                    CS_, WK_ = ch[1], ch[2]
                    KU_ = 128 // CS_ // WK_
                    st["router_rrc_bases"] = (ch_["base"], cl_["base"])
                    if f"router_rrcu_{CS_}_{WK_}" not in st:
                        u_ = torch.stack([ch_["units"].view(16, CS_, WK_, KU_, 1536), cl_["units"].view(16, CS_, WK_, KU_, 1536)], dim=4)
                        st[f"router_rrcu_{CS_}_{WK_}"] = u_.reshape(16 * CS_ * WK_, 2 * KU_, 1536).contiguous().to(dev)
                    rl_ = []
                    for part_, c_ in ((0, ch_), (1, cl_)):
                        rr_, cc_ = c_["rows"].cpu(), c_["cols"].cpu()
                        kb_ = cc_ // 64
                        rl_.append(((rr_ // 16) * CS_ + kb_ // (WK_ * KU_), (kb_ // KU_) % WK_, 2 * (kb_ % KU_) + part_, rr_, cc_, c_["hb"].cpu(), c_["lb"].cpu()))
                    tab_ = _records(*[torch.cat([r_[i_] for r_ in rl_]) for i_ in range(7)], 16 * CS_, WK_)[:, :, 0]
                    assert bool((tab_[:, 16:] == -1).all()), "rrc: more than 16 escape records in a warp"
                    st["plans"][("router", ch)] = tab_[:, :16].contiguous().to(dev)
                except AssertionError as e:
                    print(f"[tune] router {ch} skipped: {e}", flush=True)
            if ch[0] == "rrt" and f"router_rrtu_{ch[1]}_{ch[2]}" not in st:''')
open(root + out_name, 'w').write(s)
print("rrc router candidate")
