# agent_router4 integration: <base generator, default agent_router4/make_rtz.py> + the rts small-m router kernels.
#   ("rts", T, KBC, ABL, OPT)  m <= T (T = 8 / 16 / 32 >= the bucket): 128 work CTAs (8 m64 W tiles x 128 / KBC K
#       ranges, plain launch, one per SM) + 4 zeroing CTAs, cp.async-fed SS wgmma m64nTk16 on the uncompressed hi / lo
#       pack (st["router_pkz"], shared with rtz), fp32 red.add into the output; tick / ready = st["rtw_sync"][ch].
#       OPT 128 = W-tile-fastest CTA order. ABL must be 0 in submissions.
# Every rts candidate must be in RTS_INST. Source: scratch/agent_router4/rts.cu, snapshotted into src/rts.cu.
# usage (as GEN): GEN=agent_router4/make_rts.py RTS_BASE=agent_router4/make_rtz.py RTZ_BASE=make_wqx.py \
#                 WQX_BASE=make_r8ri.py WQX_SRC=src/wqxs.cu python3 scratch/make_from_cands.py vNN cands.txt
import os, subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out, cands = sys.argv[1], sys.argv[2]
base = os.environ.get('RTS_BASE', 'agent_router4/make_rtz.py')
subprocess.run(['python3', root + 'scratch/' + base, out, cands], check=True, cwd=root)
s = open(root + out).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, (old[:90], s.count(old))
    s = s.replace(old, new)


RTS_INST = [(8, 8, 0, 128), (16, 8, 0, 128), (32, 8, 0, 128), (8, 8, 0, 0), (16, 8, 0, 0), (32, 8, 0, 0)]
ksrc = ('#define RTS_LIST ' + ' '.join('RTSL(' + ', '.join(str(v) for v in c) + ')' for c in RTS_INST) + '\n'
        + open(root + 'scratch/agent_router4/rts.cu').read())
open(root + 'src/rts.cu', 'w').write(ksrc)

rep('@@RTZ_CU@@\n', '@@RTZ_CU@@\n@@RTS_CU@@\n')
rep('void og_run(', 'void rts_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, '
    'torch::Tensor tl, int64_t T, int64_t KBC, int64_t ABL, int64_t OPT);\nvoid og_run(')
rep('"rtz_run"]', '"rtz_run", "rts_run"]')
rep('''    if ch[0] == "rtz":    #''', '''    if ch[0] == "rts":    # ("rts", T, KBC, ABL, OPT): m <= T, cluster-free small-m router (src/rts.cu)
        tk, rd = st["rtw_sync"][ch]
        ext.rts_run(st["router_pkz"], x, out, tk, rd, st["nodbg"], ch[1], ch[2], ch[3], ch[4])
        return
    if ch[0] == "rtz":    #''')
rep('''            if ch[0] == "rtz" and ch not in st.setdefault("rtw_sync", {}):''', '''            if ch[0] == "rts" and ch not in st.setdefault("rtw_sync", {}):
                # per-configuration call counters (132 CTAs) and W-tile epochs (src/rts.cu zeroing CTAs)
                st["rtw_sync"][ch] = (torch.zeros(4096, dtype=torch.int32, device=dev), torch.zeros(1024, dtype=torch.int32, device=dev))
            if ch[0] == "rts" and "router_pkz" not in st:
                st["router_pkz"] = torch.stack([hi.view(8, 4, 8, 128, 64), lo.view(8, 4, 8, 128, 64)], dim=2).permute(0, 4, 1, 2, 3, 5).contiguous().view(-1).to(dev)
            if ch[0] == "rtz" and ch not in st.setdefault("rtw_sync", {}):''')
open(root + out, 'w').write(s)
print("rts: router m <= 32 candidates (rts)")
