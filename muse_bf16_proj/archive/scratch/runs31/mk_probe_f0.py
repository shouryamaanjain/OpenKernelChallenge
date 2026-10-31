# probe_f0 = sub_v111 + wqx F0 (src/wqx_gx_f0.cu: W chunk 0 split so each warpgroup starts on its own 6 KB) candidates
# for unpooler m=128 + the [rdtl] rd timeline hook (from mk_probe_rdtl.py). usage: mk_probe_f0.py [--no-rdtl] out.py
import sys
args = [a for a in sys.argv[1:] if not a.startswith('--')]
out = args[0] if args else 'scratch/runs31/probe_f0.py'
base = 'scratch/runs31/sub_v111.py' if '--no-rdtl' in sys.argv else 'scratch/runs31/probe_rdtl.py'
src = open(base).read()
g0, g1 = open('src/wqx_gx.cu').read(), open('src/wqx_gx_f0.cu').read()
assert src.count(g0) == 1
src = src.replace(g0, g1)
old = '#define WQX_LIST(X) X(4, 3, 2, 134615040) X(4, 3, 2, 134610944)'
assert src.count(old) == 1
src = src.replace(old, '#define WQX_LIST(X) X(4, 3, 2, 134615552) X(3, 3, 2, 134615552) X(4, 3, 2, 134615040) X(4, 3, 2, 134610944)')
oc = "    ('unpooler', 128): [('wqx', 4, 3, 2, 134615040), "
assert src.count(oc) == 1
src = src.replace(oc, "    ('unpooler', 128): [('wqx', 4, 3, 2, 134615552), ('wqx', 3, 3, 2, 134615552), ('wqx', 4, 3, 2, 134615040), ")
for nm in ('muse_proj_rdtl1', 'muse_proj_v111'):
    if nm in src:
        src = src.replace(f'load_inline("{nm}"', 'load_inline("muse_proj_f0a"', 1)
assert 'muse_proj_f0a' in src
open(out, 'w').write(src)
print(out, len(src))
