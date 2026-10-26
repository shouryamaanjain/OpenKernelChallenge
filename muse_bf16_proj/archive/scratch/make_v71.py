# v71 = v70 + rtc2 router candidates at m = 8 / 16 / 32 (NT 16 / 32 token tiles, cluster 16 along K)
# usage: python3 scratch/make_v71.py <out_tmpl> <cands_file>; then python3 src/mk2.py <out_tmpl> sub_v71.py
import subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out, cands = sys.argv[1], sys.argv[2]
subprocess.run(['python3', root + 'scratch/make_v70.py', out, cands], check=True, cwd=root)
s = open(root + out).read()
s = s.replace('Dense projections with losslessly compressed weights (v70)', 'Dense projections with losslessly compressed weights (v71)')
open(root + out, 'w').write(s)
print("v71: rtc2 small-m router candidates")
