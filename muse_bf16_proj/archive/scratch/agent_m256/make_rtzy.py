# agent_m256 integration: <base generator with rtz> + rtzy router candidates ("rtzy", RW, KBC, STG, NH, LDR, CL, ABL, OPT).
# rtzy = src/rtzy.cu (copy of rtz + OPT 512 dedicated zeroing CTAs [grid + 4: needs >= 132 tick entries], OPT 1024 staged
# first issue, OPT 2048 bulk-reduce epilogue [slower, do not ship]); same packing (st["router_pkz"]) and per-candidate
# sync tensors (st["rtw_sync"][ch]) as rtz. The kernel source is snapshotted into src/rtzys.cu with RTZY_LIST = RTZY_INST.
# H200 (probe a117ee4361c14fec): m=256 (2,8,7,2,3,1,0,641) 6.18 and (2,8,6,2,3,1,0,1152) 6.18 vs rtz (2,8,7,..,129) 6.40
# and (2,8,6,..,128) 6.34; m=128 no gain (rtz 129 / 128 4.32 / 4.35 best).
# usage (as GEN): GEN=agent_m256/make_rtzy.py RTZY_BASE=agent_router4/make_rtz.py RTZ_BASE=make_wqx.py WQX_BASE=make_r8ri.py \
#   python3 scratch/make_from_cands.py vNN cands.txt
import os, subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out, cands = sys.argv[1], sys.argv[2]
base = os.environ.get('RTZY_BASE', 'agent_router4/make_rtz.py')
subprocess.run(['python3', root + 'scratch/' + base, out, cands], check=True, cwd=root)
s = open(root + out).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, (old[:90], s.count(old))
    s = s.replace(old, new)


# instantiations (RW, KBC, STG, NH, LDR, CL, ABL, OPT & ~64)
RTZY_INST = [(2, 8, 7, 2, 3, 1, 0, 641), (2, 8, 6, 2, 3, 1, 0, 1152)]
ksrc = ('#define RTZY_LIST ' + ' '.join('RTZYL(' + ', '.join(str(v) for v in c) + ')' for c in RTZY_INST) + '\n'
        + open(root + 'src/rtzy.cu').read())
open(root + 'src/rtzys.cu', 'w').write(ksrc)

rep('@@RTZ_CU@@\n', '@@RTZ_CU@@\n@@RTZYS_CU@@\n')
rep('void og_run(', 'void rtzy_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, '
    'torch::Tensor tl, int64_t RW, int64_t KBC, int64_t STG, int64_t NH, int64_t LDR, int64_t CL, int64_t ABL, int64_t OPT);\n'
    'void og_run(')
import re as _re
_m = _re.search(r'"rtz_run"[^\]]*\]', s)   # function list ends after rtz_run (and maybe rts_run, ...)
assert _m, "no rtz_run in the function list"
s = s[:_m.end() - 1] + ', "rtzy_run"]' + s[_m.end():]
rep('''    if ch[0] == "rtz":    # ("rtz", RW, KBC, STG, NH, LDR, CL, ABL, OPT)''', '''    if ch[0] == "rtzy":   # ("rtzy", RW, KBC, STG, NH, LDR, CL, ABL, OPT): rtz + zeroing CTAs / staged issue (src/rtzy.cu)
        tk, rd = st["rtw_sync"][ch]
        ext.rtzy_run(st["router_pkz"], x, out, tk, rd, st["nodbg"], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7], ch[8])
        return
    if ch[0] == "rtz":    # ("rtz", RW, KBC, STG, NH, LDR, CL, ABL, OPT)''')
rep('''            if ch[0] == "rtz" and ch not in st.setdefault("rtw_sync", {}):''',
    '''            if ch[0] in ("rtz", "rtzy") and ch not in st.setdefault("rtw_sync", {}):''')
rep('''            if ch[0] == "rtz" and "router_pkz" not in st:''', '''            if ch[0] in ("rtz", "rtzy") and "router_pkz" not in st:''')
open(root + out, 'w').write(s)
print("rtzy: router m = 33..256 candidates (rtzy)")
