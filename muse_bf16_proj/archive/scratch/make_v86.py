# v86 = v85 + nearby-shape guard: a pinned cuBLASLt config ("lt" candidates) was chosen at its bucket's exact m; at
# other m it can take cuBLAS's slow partial-tile path (pooler m=200 47 us vs 31 at m=256 on the H100), so off-bucket
# token counts use the default cuBLAS heuristic (SGLang's own path) instead.
# usage: python3 scratch/make_v86.py <out_tmpl> <cands_file>
import subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out, cands = sys.argv[1], sys.argv[2]
subprocess.run(['python3', root + 'scratch/make_v85.py', out, cands], check=True, cwd=root)
s = open(root + out).read()
def rep(old, new):
    global s
    assert s.count(old) == 1, old[:90]
    s = s.replace(old, new)
rep('''    ch = st["choice"].get((layer, b)) if b is not None else None
    if ch is None:''', '''    ch = st["choice"].get((layer, b)) if b is not None else None
    if ch is not None and ch[0] == "lt" and m != b:   # pinned cuBLASLt configs only at the m they were tuned for
        ch = None
    if ch is None:''')
s = s.replace('Dense projections with losslessly compressed weights (v85)', 'Dense projections with losslessly compressed weights (v86)')
open(root + out, 'w').write(s)
print("v86: lt only at the bucket's m")
