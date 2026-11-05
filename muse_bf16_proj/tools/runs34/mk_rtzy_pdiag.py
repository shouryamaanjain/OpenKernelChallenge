# LOCAL diagnostic only (never a judge build): rtzy prologue stamps with clock64 (cycles from the CTA's own entry) in tl
# slots 12..15 (overwriting k-block stamps 4..7): 12 = after the epoch atomicAdd (thread NCT, its return value used),
# 13 = after the barrier init (tid 0), 14 = after __syncthreads (tid 0), 15 = consumer tid 0 at the "issued" point.
import re
SRC, DST, MOD = 'scratch/runs34/probe_tl54.py', 'scratch/runs34/pdiag_rtzy.py', 'muse_proj_pdiag'
s = open(SRC).read()
a = s.index("namespace rtzy {"); b = s.index("}  // namespace rtzy", a)
body = s[a:b]
def sub1(old, new):
    global body
    assert body.count(old) == 1, (body.count(old), old[:80]); body = body.replace(old, new)
sub1("  if (tlc && tid == 0) tlc[0] = gtime();\n", "  if (tlc && tid == 0) tlc[0] = gtime();\n  const long long c_entry = clock64();\n")
sub1("  if (tid == NCT) epf = atomicAdd(tick + blockIdx.x, 1u);\n",
     "  if (tid == NCT) { epf = atomicAdd(tick + blockIdx.x, 1u); if (tlc) tlc[12] = clock64() - c_entry + (long long)(epf & 0); }\n")
sub1("    asm volatile(\"fence.mbarrier_init.release.cluster;\" ::: \"memory\");\n  }\n  __syncthreads();\n",
     "    asm volatile(\"fence.mbarrier_init.release.cluster;\" ::: \"memory\");\n    if (tlc) tlc[13] = clock64() - c_entry;\n  }\n  __syncthreads();\n  if (tlc && tid == 0) tlc[14] = clock64() - c_entry;\n")
sub1("  if (tlc && tid == 0) tlc[1] = gtime();\n", "  if (tlc && tid == 0) { tlc[1] = gtime(); tlc[15] = clock64() - c_entry; }\n")
s = s[:a] + body + s[b:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(s)
print('ok', DST)
