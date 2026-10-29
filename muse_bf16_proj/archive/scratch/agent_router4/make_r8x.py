# agent_router4: <base generator, default agent_router4/make_rtz.py> with src/r8.cu replaced by r8x.cu (snapshot ->
# src/r8x.cu): r8 + OB bit 7 (128, XF) = x loads issued before the weight units. Host side unchanged (bit 7 is only
# read by the kernel). usage (as GEN):
#   GEN=agent_router4/make_r8x.py R8X_BASE=agent_router4/make_rtz.py RTZ_BASE=make_wqx.py WQX_BASE=make_r8ri.py \
#   WQX_SRC=scratch/agent_m128b/wqx_body_probe2.cu python3 scratch/make_from_cands.py vNN cands.txt
import os, subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out, cands = sys.argv[1], sys.argv[2]
base = os.environ.get('R8X_BASE', 'agent_router4/make_rtz.py')
subprocess.run(['python3', root + 'scratch/' + base, out, cands], check=True, cwd=root)
s = open(root + out).read()
assert s.count('@@R8_CU@@') == 1, s.count('@@R8_CU@@')
s = s.replace('@@R8_CU@@', '@@R8X_CU@@')
open(root + 'src/r8x.cu', 'w').write(open(root + 'scratch/agent_router4/r8x.cu').read())
open(root + out, 'w').write(s)
print("r8x: r8 with XF (x loads first, OB bit 7)")
