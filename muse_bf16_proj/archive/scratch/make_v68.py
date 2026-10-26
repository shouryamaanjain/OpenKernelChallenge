# v68 = v67 + unpooler m=16/32 wq CL2 candidates; v67 = v66 + o m=16/32 wq CL2 candidates; v66 = v65 + small-CTA cluster-split wq candidates at m=8/16 (qkv CL11, pooler CL6, unpooler CL3); v65 = v64 + pooler m=32 wq 6-way cluster split (384 small CTAs; candidate); v64 = v63 with the piecewise cluster epilogue (ownership by 512 B pieces when CL > warp blocks); v63 = v62 + qkv m=32 wq with an 11-way cluster K split (396 CTAs, 3 per SM; candidates); v62 = v61 + wider rtw expert tiles (candidates only); v61 = v60 + r8 (8-row strips, swapped mma operands, no cross-CTA reduction) for the unpooler slice (m <= 8)
# usage: python3 scratch/make_v61.py <out_tmpl> <cands_file>
import subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out, cands = sys.argv[1], sys.argv[2]
subprocess.run(['python3', root + 'scratch/make_v60.py', out, cands], check=True, cwd=root)
s = open(root + out).read()
def rep(old, new):
    global s
    assert s.count(old) == 1, old[:90]
    s = s.replace(old, new)
rep('@@RRC_CU@@\n', '@@RRC_CU@@\n@@R8_CU@@\n')
rep('void ol_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NT);\n',
    'void ol_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NT);\n'
    'void r8_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t base, int64_t NW, int64_t OB);\n')
rep('"ol_run", "rrc_run"]', '"ol_run", "rrc_run", "r8_run"]')
host = open(root + 'scratch/r8/r8host.py').read().replace('import torch\n', '', 1)
rep('def compress_bf16(w: torch.Tensor):', host.strip() + '\n\n\ndef compress_bf16(w: torch.Tensor):')
# dispatch (before the sliced/esc lookup of the compressed kernels)
rep('''    sliced = layer == "unpooler" and m <= 8
    esc = st["plans"][(layer + ("_s" if sliced else ""), ch)]''',
'''    sliced = layer == "unpooler" and m <= 8
    if ch[0] == "r8":   # 8-row strips over the whole K: no cross-CTA reduction
        ext.r8_run(st[layer + "_r8u" + ("_s" if sliced else "")], x, out, st["plans"][(layer + ("_s" if sliced else ""), ch)],
                   st[layer + "_r8b" + ("_s" if sliced else "")], ch[1], ch[2])
        return
    esc = st["plans"][(layer + ("_s" if sliced else ""), ch)]''')
# prepare: r8 units + records (from the sliced rows of the weights)
rep('''                elif ch[0] == "rd":
                    WK_, CS_ = ch[3], ch[4]''',
'''                elif ch[0] == "r8":
                    sfx = "_s" if sliced else ""
                    if name + "_r8u" + sfx not in st:
                        c8 = compress_r8(w[:Sl * 16].contiguous(), _d9)
                        st[name + "_r8u" + sfx], st[name + "_r8b" + sfx] = c8["units"].to(dev), c8["base"]
                        st[name + "_r8c" + sfx] = c8
                    c8 = st[name + "_r8c" + sfx]
                    try:
                        st["plans"][key] = plan_r8(c8["S8"], c8["KH"], ch[1], c8["rows"], c8["cols"], c8["hb"]).to(dev)
                    except AssertionError as e:
                        print(f"[tune] {name} {ch} skipped: {e}", flush=True)
                elif ch[0] == "rd":
                    WK_, CS_ = ch[3], ch[4]''')
s = s.replace('Dense projections with losslessly compressed weights (v60)', 'Dense projections with losslessly compressed weights (v68)')
open(root + out, 'w').write(s)
print("r8 candidate")
