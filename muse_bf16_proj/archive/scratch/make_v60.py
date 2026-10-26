# v60 = v59 + rd x L2 bulk prefetch (code bit 20) candidates for qkv m=1/8/16; v59 = v58 + 3-deep cp.async W rings for pooler/unpooler m=16 rd (candidates only); v58 = v57 + wq x-tile L2 prefetch option (candidate tuple element 10: xpf -> abl_dp bit 28)
# usage: python3 scratch/make_v58.py <out_tmpl> <cands_file>
import subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out, cands = sys.argv[1], sys.argv[2]
subprocess.run(['python3', root + 'scratch/make_v56.py', out, cands], check=True, cwd=root)
s = open(root + out).read()
old = """                   ((ch[6] % 20) << 16) | (ch[7] << 20) | (so << 24) | ((ch[6] // 20) << 25))"""
new = """                   ((ch[6] % 20) << 16) | (ch[7] << 20) | (so << 24) | ((ch[6] // 20) << 25) | ((ch[9] if len(ch) > 9 else 0) << 28))"""
assert s.count(old) == 1, "wq abl_dp line"
s = s.replace(old, new)
s = s.replace('Dense projections with losslessly compressed weights (v56)', 'Dense projections with losslessly compressed weights (v60)')
open(root + out, 'w').write(s)
print("wq x prefetch option")
