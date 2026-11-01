# Build <dst> = <src> + rd cluster scheduling policy (rd_run code bit 46: LoadBalancing, bit 47: Spread) on the cluster
# launches (CS > 1). Default placement puts every cluster-4 rd launch (qkv m=16 (2,1,4,4), unpooler m=1/8 (1,2,8,4))
# on 124 of the 132 SMs (H100 and H200 timelines). Twins of the CS > 1 rd candidates of qkv m=16 / unpooler m=1 / 8.
#   python3 scratch/runs31/mk_sub_clp.py scratch/runs31/sub_v119d.py scratch/runs31/sub_v119clp.py muse_proj_v119clp
import re, sys
SRC, DST, MOD = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(SRC).read()
n0 = len(src)
LB, SP = 1 << 46, 1 << 47

def sub1(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (src.count(old), old[:120])
    src = src.replace(old, new)

sub1('''void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,
            int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);''',
'''void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,
            int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9in_) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  // code bits 46 / 47 (host only): cluster scheduling policy LoadBalancing / Spread for the CS > 1 cluster launches
  const int64_t D9 = D9in_ & ~((1LL << 46) | (1LL << 47));
  const int CPOL_ = ((D9in_ >> 46) & 1) ? 2 : ((D9in_ >> 47) & 1) ? 1 : 0;''')
old_l = '''    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \\
    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \\
    lc.attrs = at; lc.numAttrs = 1;                                                                                  \\
    cudaLaunchKernelEx(&lc, kf, wp, xp, op, ep, m, N, K, (int)KB, b4, '''
new_l = '''    cudaLaunchAttribute at[2]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \\
    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \\
    at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;                                                 \\
    at[1].val.clusterSchedulingPolicyPreference = CPOL_ == 2 ? cudaClusterSchedulingPolicyLoadBalancing : cudaClusterSchedulingPolicySpread; \\
    lc.attrs = at; lc.numAttrs = CPOL_ ? 2 : 1;                                                                      \\
    cudaLaunchKernelEx(&lc, kf, wp, xp, op, ep, m, N, K, (int)KB, b4, '''
assert src.count(old_l) == 2, src.count(old_l)
src = src.replace(old_l, new_l)

# twins of the CS > 1 rd candidates (plan code ignores bits 46 / 47)
n_add = 0
for key in ["'qkv_gate', 16", "'unpooler', 1", "'unpooler', 8"]:
    m_ = re.search(r"^    \(" + re.escape(key) + r"\): \[(.*)\],$", src, re.M)
    cands = eval('[' + m_.group(1) + ']')
    add = []
    for c in cands:
        if c[0] == 'rd' and c[4] > 1:
            for b in (LB, SP):
                tw = c[:5] + (c[5] | b,)
                if tw not in cands and tw not in add:
                    add.append(tw)
    n_add += len(add)
    src = src.replace(m_.group(0), '    (' + key + '): [' + ', '.join(repr(c) for c in cands + add) + '],', 1)
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
assert len(set(mods)) == 1, mods
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(SRC, '->', DST, n0, len(src), 'twins', n_add)
