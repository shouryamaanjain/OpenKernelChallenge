# wqx (agent m128b, src/wqx_body.cu): <base generator> + ("wqx", WS, XS, S, ABL) candidates for m <= 128: 128-row CTAs,
# 2 consumer warpgroups x 64 rows, register-decoded 12-bit weights as the wgmma A operand, K split over cluster pairs
# (S = 2). Host: wqg_starts / wqg_stream (scratch/agent_m128/wqg_host.py) + plan_wqx (scratch/agent_m128b/wqx_host.py).
# The kernel source is snapshotted into src/wqxs.cu (env WQX_SRC, default src/wqx_body.cu); make_from_cands.py writes
# WQX_LIST from the candidates.
# usage (as GEN): GEN=make_wqx.py python3 scratch/make_from_cands.py vNN cands.txt   (env WQX_BASE: base generator)
import os, subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out, cands = sys.argv[1], sys.argv[2]
base = os.environ.get('WQX_BASE', 'make_r8ri.py')
subprocess.run(['python3', root + 'scratch/' + base, out, cands], check=True, cwd=root)
s = open(root + out).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, (old[:90], s.count(old))
    s = s.replace(old, new)


ksrc = open(root + os.environ.get('WQX_SRC', 'src/wqx_body.cu')).read()
open(root + 'src/wqxs.cu', 'w').write(ksrc)
SG = 'torch::Tensor stg' in ksrc[ksrc.index('void wqx_run('):ksrc.index('void wqx_run(') + 400]   # S = 4 era: + stg, sync

wh = open(root + 'scratch/agent_m128/wqg_host.py').read()
xh = open(root + 'scratch/agent_m128b/wqx_host.py').read()
HOST = ('\n# wqx host side (scratch/agent_m128/wqg_host.py: K ranks + stream order; scratch/agent_m128b/wqx_host.py: records)\n'
        + wh[wh.index('def wqg_starts'):wh.index('def _nat_lane_elem')] + xh[xh.index('def _nat_lane_elem'):].rstrip() + '\n\n\n')

rep('@@RTX_CU@@\n', '@@RTX_CU@@\n@@WQXS_CU@@\n')
rep('void og_run(', 'void wqx_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, '
    'int64_t WS, int64_t XS, int64_t S, torch::Tensor dbg, int64_t abl, torch::Tensor kbs' + (', torch::Tensor stg, torch::Tensor sync' if SG else '') + ');\nvoid og_run(')
rep('"rtx_run"]', '"rtx_run", "wqx_run"]')
rep('\nCANDS = {', HOST + 'CANDS = {')
rep('''    if ch[0] == "lt":
        # pinned cuBLASLt config''', '''    if ch[0] == "wqx":   # ("wqx", WS, XS, S, ABL): m <= 128, N % 128 == 0
        ust_, esc_, kbs_ = st["plans"][(layer, ch)]
        ext.wqx_run(ust_, x, out, esc_, st[layer + "_KB"], st[layer + "_base"], ch[1], ch[2], ch[3], st["nodbg"], ch[4], kbs_@@SGARGS@@)
        return
    if ch[0] == "lt":
        # pinned cuBLASLt config''')
rep('''                  if ch[0] == "wq":
''', '''                  if ch[0] == "wqx":
                      assert not sliced
                      if key not in st["plans"]:
                          if name + "_nunits" not in st:
                              cn = compress_nat(w)
                              assert cn["base"] == comp["base"]
                              st[name + "_nunits"] = cn["units"]
                          if f"{name}_wqu2" not in st:
                              st[f"{name}_wqu2"] = wg_units(st[name + "_nunits"], 2)
                          gw_ = 2 if ch[4] & 262144 else 1
                          starts_ = wqg_starts(KB, ch[3], 2, 0)
                          skey_ = f"{name}_wqx_" + "_".join(map(str, starts_)) + f"_g{gw_}"
                          if skey_ not in st:
                              st[skey_] = wqg_stream(st[f"{name}_wqu2"], starts_, gw_)
                          st["plans"][key] = (st[skey_], plan_wqx(S, KB, starts_, r_, c_, h_).to(dev),
                                              torch.tensor(starts_, dtype=torch.int64))
                          if "wqx_dumf" not in st:   # stg / sync are used only by S = 4
                              st["wqx_dumf"] = torch.zeros(1, dtype=torch.float32, device=dev)
                              st["wqx_dumi"] = torch.zeros(1, dtype=torch.int32, device=dev)
                      continue
                  if ch[0] == "wq":
''')
s = s.replace('@@SGARGS@@', ', st["wqx_dumf"], st["wqx_dumi"]' if SG else '')
open(root + out, 'w').write(s)
print("wqx: m=128 wqx candidates" + (" (stg / sync signature)" if SG else ""))
