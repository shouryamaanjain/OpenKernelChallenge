# agent_router4 integration: <base generator> + the rtz router kernels (m = 33..256) as tuner candidates.
#   ("rtz", RW, KBC, STG, NH, LDR, CL, ABL, OPT)  cp.async-fed SS / RS wgmma (W hi / lo rows as A, x as B, 128 tokens per
#       CTA), RW m64 W tiles per CTA, K split 128 / KBC with fp32 red.add into the output + call-epoch zeroing protocol
#       (tick / ready = st["rtw_sync"][ch]), STG ring stages (>= KBC: resident), NH helper warpgroups, LDR copy issuers
#       (0 consumers, 1 helpers, 3 helpers + consumer refills), CL cluster pairs (2: DSMEM half-partials; slower),
#       ABL must be 0 in submissions, OPT 1 = RS (A by ldmatrix), 64 = cluster-attribute launch, 128 = tile-fastest
#       CTA order. Source: scratch/agent_router4/rtz.cu, snapshotted into src/rtz.cu with RTZ_LIST = RTZ_INST below.
# Every rtz candidate used by CANDS must be in RTZ_INST (OPT bit 64 is a launch flag, not an instantiation key).
# usage (as GEN for make_from_cands.py):
#   GEN=agent_router4/make_rtz.py RTZ_BASE=make_wqx.py WQX_BASE=make_r8ri.py python3 scratch/make_from_cands.py vNN cands.txt
import os, subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out, cands = sys.argv[1], sys.argv[2]
base = os.environ.get('RTZ_BASE', 'make_wqx.py')
subprocess.run(['python3', root + 'scratch/' + base, out, cands], check=True, cwd=root)
s = open(root + out).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, (old[:90], s.count(old))
    s = s.replace(old, new)


# instantiations (RW, KBC, STG, NH, LDR, CL, ABL, OPT & ~64)
RTZ_INST = [
    (1, 8, 8, 1, 3, 1, 0, 129), (1, 8, 8, 1, 3, 1, 0, 1), (1, 8, 8, 1, 0, 1, 0, 0), (1, 8, 8, 1, 0, 1, 0, 1),
    (1, 8, 8, 1, 3, 1, 0, 128), (1, 8, 8, 1, 0, 1, 0, 129),
    (2, 8, 6, 2, 3, 1, 0, 129), (2, 8, 6, 2, 3, 1, 0, 1), (2, 8, 7, 2, 3, 1, 0, 129), (2, 8, 6, 2, 3, 1, 0, 128),
    (2, 8, 6, 1, 0, 1, 0, 129),
]
ksrc = ('#define RTZ_LIST ' + ' '.join('RTZL(' + ', '.join(str(v) for v in c) + ')' for c in RTZ_INST) + '\n'
        + open(root + 'scratch/agent_router4/rtz.cu').read())
open(root + 'src/rtz.cu', 'w').write(ksrc)

if '@@WQXS_CU@@\n' in s:   # base with wqx (make_wqx.py) or without (make_r8ri.py)
    rep('@@WQXS_CU@@\n', '@@WQXS_CU@@\n@@RTZ_CU@@\n')
else:
    rep('@@RTX_CU@@\n', '@@RTX_CU@@\n@@RTZ_CU@@\n')
rep('void og_run(', 'void rtz_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, '
    'torch::Tensor tl, int64_t RW, int64_t KBC, int64_t STG, int64_t NH, int64_t LDR, int64_t CL, int64_t ABL, int64_t OPT);\n'
    'void og_run(')
if '"rtx_run", "wqx_run"]' in s:
    rep('"rtx_run", "wqx_run"]', '"rtx_run", "wqx_run", "rtz_run"]')
else:
    rep('"rtx_run"]', '"rtx_run", "rtz_run"]')
rep('''    if ch[0] == "rtc2":   # packed hi / lo of 64-expert tiles, cluster K split''', '''    if ch[0] == "rtz":    # ("rtz", RW, KBC, STG, NH, LDR, CL, ABL, OPT): cp.async-fed wgmma, K split + red.add (src/rtz.cu)
        tk, rd = st["rtw_sync"][ch]
        ext.rtz_run(st["router_pkz"], x, out, tk, rd, st["nodbg"], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7], ch[8])
        return
    if ch[0] == "rtc2":   # packed hi / lo of 64-expert tiles, cluster K split''')
rep('''            if ((ch[0] == "rtc2") or (ch[0] == "rtx" and not ch[2])) and "router_pk64" not in st:''', '''            if ch[0] == "rtz" and ch not in st.setdefault("rtw_sync", {}):
                # per-configuration call counters (one per CTA) and tile epochs (src/rtz.cu zeroing protocol)
                st["rtw_sync"][ch] = (torch.zeros(4096, dtype=torch.int32, device=dev), torch.zeros(1024, dtype=torch.int32, device=dev))
            if ch[0] == "rtz" and "router_pkz" not in st:
                # [8 m64 tiles][128 k-blocks][64 rows][64 k]: tile row 16 w + 8 h + g = (h ? lo : hi) of expert 32 tile + 8 w + g
                st["router_pkz"] = torch.stack([hi.view(8, 4, 8, 128, 64), lo.view(8, 4, 8, 128, 64)], dim=2).permute(0, 4, 1, 2, 3, 5).contiguous().view(-1).to(dev)
            if ((ch[0] == "rtc2") or (ch[0] == "rtx" and not ch[2])) and "router_pk64" not in st:''')
open(root + out, 'w').write(s)
print("rtz: router m = 33..256 candidates (rtz)")
