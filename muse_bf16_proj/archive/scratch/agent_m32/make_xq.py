# xq (agent_m32, src/m32_body.cu): <base generator> + ("xq", NT, NWG, CL, KQ, GW, WS, XC, XS, XR) candidates for m <= NT
# (one token tile): wgmma RS on 12-bit units in big TMA chunks, x resident (XR 1) or in stages with W (XR 0 / 2), VE
# escape corrections mid-loop, distributed epilogue. Host: xq_pack (scratch/agent_m32/xq_host.py).
# The kernel source (with src/wgrs.inc inlined) is snapshotted into src/m32s.cu (env XQ_SRC, default src/m32_body.cu);
# scratch/agent_m32/build_sub.py writes XQ_LIST from the candidates.
# usage (as GEN): python3 scratch/agent_m32/build_sub.py <name> <cands file>   (env XQ_BASE: base generator, default
# make_r8ri.py = the v98 chain)
import os, subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out, cands = sys.argv[1], sys.argv[2]
base = os.environ.get('XQ_BASE', 'make_r8ri.py')
subprocess.run(['python3', root + 'scratch/' + base, out, cands], check=True, cwd=root)
s = open(root + out).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, (old[:90], s.count(old))
    s = s.replace(old, new)


ksrc = open(root + os.environ.get('XQ_SRC', 'src/m32_body.cu')).read().replace('// @@WGRS@@', open(root + 'src/wgrs.inc').read())
open(root + 'src/m32s.cu', 'w').write(ksrc)

xh = open(root + 'scratch/agent_m32/xq_host.py').read()
HOST = ('\n# xq host side (scratch/agent_m32/xq_host.py: chunked stream order + VE records)\n'
        + xh[xh.index('def xq_pack'):].rstrip() + '\n\n\n')

rep('@@RTX_CU@@\n', '@@RTX_CU@@\n@@M32S_CU@@\n')
rep('void og_run(', 'void xq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor vek, '
    'int64_t base, torch::Tensor cfg, torch::Tensor dbg);\nvoid og_run(')
rep('"rtx_run"]', '"rtx_run", "xq_run"]')
rep('\nCANDS = {', HOST + 'CANDS = {')
rep('''    if ch[0] == "lt":
        # pinned cuBLASLt config''', '''    if ch[0] == "xq":   # ("xq", NT, NWG, CL, KQ, GW, WS, XC, XS, XR): m <= NT (src/m32s.cu)
        pk_ = st["plans"][(layer, ch)]
        ext.xq_run(pk_[0], x, out, pk_[1], pk_[2], st[layer + "_base"], pk_[3], st["nodbg"])
        return
    if ch[0] == "lt":
        # pinned cuBLASLt config''')
rep('''                  if ch[0] == "wq":
''', '''                  if ch[0] == "xq":
                      assert not sliced
                      if key not in st["plans"]:
                          if name + "_nunits" not in st:
                              cn = compress_nat(w)
                              assert cn["base"] == comp["base"]
                              st[name + "_nunits"] = cn["units"]
                          cn_ = dict(units=st[name + "_nunits"], S=S, KB=KB, rows=r_, cols=c_, hb=h_)
                          pk_ = xq_pack(cn_, w, ch[2], ch[3], ch[4], ch[5])
                          st["plans"][key] = (pk_["stream"], pk_["esc"], pk_["vek"], torch.tensor(list(ch[1:]) + [0], dtype=torch.int64))
                      continue
                  if ch[0] == "wq":
''')
open(root + out, 'w').write(s)
print("xq: m <= 32 xq candidates")
