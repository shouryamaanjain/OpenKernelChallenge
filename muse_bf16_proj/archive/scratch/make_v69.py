# v69 = v68 with a trimmed CUDA build (same candidates): no kernel file without a candidate (wg, sk18, rt2, cg, ok),
# no legacy instantiation lists (RD_NO_LEGACY / MK_NO_LEGACY instead of RD_MORE / MK_MORE), and the kernel sources
# compiled against the light ATen / c10 headers instead of torch/extension.h (see src/mk2.py): ~148 s -> less.
# usage: python3 scratch/make_v69.py <out_tmpl> <cands_file>; then python3 src/mk2.py <out_tmpl> sub_v69.py
import subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out, cands = sys.argv[1], sys.argv[2]
subprocess.run(['python3', root + 'scratch/make_v68.py', out, cands], check=True, cwd=root)
s = open(root + out).read()
def rep(old, new):
    global s
    assert s.count(old) == 1, old[:90]
    s = s.replace(old, new)
for name in ('WG', 'SK18', 'RT2', 'CG', 'OK'):
    rep(f'@@{name}_CU@@\n', '')
rep('CUDA_SRC = r"""\n', 'CUDA_SRC = r"""\n@@LIGHT_PRELUDE@@\n')
for fn in ('wg_run', 'sk18_run', 'rt2_run', 'cg_run', 'ok_run'):
    i = s.index(f'void {fn}(', s.index('CPP_SRC = """'))
    j = s.index(');\n', i) + 3
    s = s[:i] + s[j:]
    rep(f'"{fn}", ', '')
rep('"-DMK_MORE", "-DRD_MORE", ', '"-DMK_NO_LEGACY", "-DRD_NO_LEGACY", ')
s = s.replace('Dense projections with losslessly compressed weights (v68)', 'Dense projections with losslessly compressed weights (v69)')
open(root + out, 'w').write(s)
print("v69: trimmed build")
