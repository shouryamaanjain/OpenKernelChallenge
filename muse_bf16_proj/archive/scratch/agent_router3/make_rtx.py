# agent_router3 integration: <base generator> + the src/rtx.cu router kernels (m = 33..256) as tuner candidates.
#   ("rtx", NT, ES, KBC, STG, PROMO)    W as the wgmma A operand (ES = 1: 32 experts, hi / lo rows interleaved so the
#                                       fold is in registers; ES = 0: 64 experts, hi and lo A tiles), x as B (N = NT),
#                                       K split KS = 128 / KBC, TMA reduce-add epilogue, STG-deep ring
# PROMO: bits 0-11 = L2 promotion (0 / 64 / 128 / 256); bits 12+ = opt (reduce-chunk rows log2, bit 4 x box first).
# Every configuration used by CANDS must be in src/rtx.cu's default RTX_LIST.
# usage (as GEN for make_from_cands.py): GEN=agent_router3/make_rtx.py python3 scratch/make_from_cands.py vNN cands.txt
#        env RTX_BASE: the generator this one extends (default make_v90.py)
import os, subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out, cands = sys.argv[1], sys.argv[2]
base = os.environ.get('RTX_BASE', 'make_v90.py')
subprocess.run(['python3', root + 'scratch/' + base, out, cands], check=True, cwd=root)
s = open(root + out).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, (old[:90], s.count(old))
    s = s.replace(old, new)


rep('@@RQ_CU@@\n', '@@RQ_CU@@\n@@RTX_CU@@\n')
rep('void og_run(', 'void rtx_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, torch::Tensor tl, int64_t NT, int64_t ES, int64_t KBC, int64_t STG, int64_t PROMO, int64_t ABL);\n'
    'void og_run(')
rep('"rq_zc_run", "rq_zs_run"]', '"rq_zc_run", "rq_zs_run", "rtx_run"]')
rep('''    if ch[0] == "rtc2":   # packed hi / lo of 64-expert tiles, cluster K split''', '''    if ch[0] == "rtx":    # ("rtx", NT, ES, KBC, STG, PROMO): W as A, x as B, K split + TMA reduce-add (src/rtx.cu)
        tk, rd = st["rtw_sync"][ch]
        ext.rtx_run(st["router_pkx"] if ch[2] else st["router_pk64"], x, out, tk, rd, st["nodbg"], ch[1], ch[2], ch[3], ch[4], ch[5], 0)
        return
    if ch[0] == "rtc2":   # packed hi / lo of 64-expert tiles, cluster K split''')
rep('''            if ch[0] == "rtc2" and "router_pk64" not in st:''', '''            if ch[0] == "rtx" and ch not in st.setdefault("rtw_sync", {}):
                # per-configuration call counters (one per CTA) and tile epochs (src/rtx.cu zeroing protocol)
                st["rtw_sync"][ch] = (torch.zeros(4096, dtype=torch.int32, device=dev), torch.zeros(1024, dtype=torch.int32, device=dev))
            if ch[0] == "rtx" and ch[2] and "router_pkx" not in st:
                # [8 expert tiles][128 k-blocks][4 groups][hi 8 rows | lo 8 rows][64 k]: rows 16 g + q / 16 g + 8 + q
                # are the hi / lo of expert 8 g + q (one thread holds both accumulators)
                st["router_pkx"] = torch.stack([hi.view(8, 4, 8, 128, 64).permute(0, 3, 1, 2, 4), lo.view(8, 4, 8, 128, 64).permute(0, 3, 1, 2, 4)], dim=3).contiguous().view(-1, 64).to(dev)
            if ((ch[0] == "rtc2") or (ch[0] == "rtx" and not ch[2])) and "router_pk64" not in st:''')
open(root + out, 'w').write(s)
print("rtx: router m = 33..256 candidates (rtx)")
