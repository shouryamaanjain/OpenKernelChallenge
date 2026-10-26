# v49 = v48 + all-at-t=0 rd routes for o m=1/8 and unpooler m<=8; v48 = v47 + compact 4-byte rd escape records (RD_ER4); v47 = v46 + per-warp cp.async W (WC, DPX >= 20) wq routes + plane-major rrt units; v46 = v45 + (a) wq K-phase routes for m = 16 / 32 (4 consumer warpgroups on alternate k-blocks, stream-ordered W),
# (b) rrt router at m = 8 / 16 (routertail-like: 16-way cluster split, per-warp contiguous hi+lo, 2 MMA chains,
# 4 owner ranks). CANDS from scratch/make_v46.py's PIN (H200 probe29 + local tests).
import sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out_name = sys.argv[1] if len(sys.argv) > 1 else 'src/sub49_tmpl.py'
cands_file = sys.argv[2] if len(sys.argv) > 2 else 'scratch/v49_cands.txt'
s = open(root + 'src/sub45_tmpl.py').read()
s = s.replace('load_inline("muse_proj_v45"', 'load_inline("muse_proj_v49"').replace('(v45).', '(v48).')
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
rep('"-DMK_MORE", "-DRD_MORE", "-DD9_LAYOUT"]', '"-DMK_MORE", "-DRD_MORE", "-DD9_LAYOUT", "-DRD_ER4", "-DSK_ER4", "-DMK_ER4"]')
rep('''                    st["plans"][key] = plan_sk15(Sl, KB, ch[1], r_, c_, h_, l_).to(dev)''',
    '''                    st["plans"][key] = plan_sk15(Sl, KB, ch[1], r_, c_, h_, l_)[:, :, 0].contiguous().to(dev)''')
rep('''                    st["plans"][key] = plan_sk16(Sl, KB, ch[2], r_, c_, h_, l_, ch[4]).to(dev)''',
    '''                    st["plans"][key] = plan_sk16(Sl, KB, ch[2], r_, c_, h_, l_, ch[4])[:, :, 0].contiguous().to(dev)''')
rep('''                    st["plans"][key] = plan_mk(Sl, KB, ch[2], ch[3], r_, c_, h_, l_, natural=True).to(dev)''',
    '''                    st["plans"][key] = plan_mk(Sl, KB, ch[2], ch[3], r_, c_, h_, l_, natural=True)[:, :, 0].contiguous().to(dev)''')
rep('''                        st["plans"][pk] = plan_mk(Sl, KB, ch[2], ch[3], r_, c_, h_, l_).to(dev)''',
    '''                        st["plans"][pk] = plan_mk(Sl, KB, ch[2], ch[3], r_, c_, h_, l_)[:, :, 0].contiguous().to(dev)''')
rep('''                st["plans"][("router", ch)] = plan_mk(S, 2 * KB, ch[2], ch[3], rows, cols, hb, lb, part=part).to(dev)''',
    '''                st["plans"][("router", ch)] = plan_mk(S, 2 * KB, ch[2], ch[3], rows, cols, hb, lb, part=part)[:, :, 0].contiguous().to(dev)''')
rep("""                    st["plans"][key] = plan_rd(Sl, KB, WK_, CS_, r_, c_, h_, l_).to(dev)""",
    """                    st["plans"][key] = plan_rd(Sl, KB, WK_, CS_, r_, c_, h_, l_)[:, :, 0].contiguous().to(dev)   # RD_ER4: word0 only""")
PIN = open(root + cands_file).read()
i = s.index('CANDS = {')
j = s.index('\n}\n', i) + 3
s = s[:i] + PIN + s[j:]
open(root + out_name, 'w').write(s)
print("wrote", out_name)
