# p335 (on v331b): cluster scheduling policy launch attribute (flag bits 27-28: 0 default, 1 spread, 2 load balancing),
# knob CLUSTER_POLICY: the default placement packs two CTAs of a cluster per SM while other SMs idle (decode16 sliding:
# 192 CTAs on 116 SMs, 16 idle; decode1 full: 224 CTAs on 116 SMs).
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new):
    global s
    assert s.count(old) == 1, old[:60]
    s = s.replace(old, new)
rep("""  cudaLaunchAttribute at[1];""", """  cudaLaunchAttribute at[2];""")
rep("""  cfg.numAttrs = 1;""", """  cfg.numAttrs = 1;
  if ((pt_prefetch >> 27) & 3) {   // cluster scheduling policy (1 spread, 2 load balancing)
    at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
    at[1].val.clusterSchedulingPolicyPreference = (cudaClusterSchedulingPolicy)((pt_prefetch >> 27) & 3);
    cfg.numAttrs = 2;
  }""")
rep("""V1F_COOP = 1   # verify1 full on 132 CTAs""", """CLUSTER_POLICY = 0   # cluster scheduling policy for every launch: 0 default, 1 spread, 2 load balancing (flag bits 27-28)
V1F_COOP = 1   # verify1 full on 132 CTAs""")
rep("""                  | (4194304 if oneh else 0)""", """                  | (4194304 if oneh else 0)
                  | ((CLUSTER_POLICY & 3) << 27)""")
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_v335"', s)
open(dst, "w").write(s)
print("ok")
