"""sub_v56 = sub_v55 with the attention kernels PDL-launched: they trigger their dependents at entry (the o-proj GEMV's
CTAs can launch on free SMs and prefetch their weight tiles during the attention) and wait for the qkv GEMV only
right before staging q / k / v / gates."""
SRC, OUT = "/home/ubuntu/okc-work/muse_decode_layer/sub_v55.py", "/home/ubuntu/okc-work/muse_decode_layer/sub_v56.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:80])
    s = s.replace(old, new)


W = '  asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel\n'
rep("""  }
  for (int k = tid; k < (NQ + NKV) * 8; k += NTHR) {""", "  }\n" + W + """  for (int k = tid; k < (NQ + NKV) * 8; k += NTHR) {""")
rep("""  cluster_arrive();
  for (int k = tid; k < (NQ + NKV) * 8; k += NT8) {""", "  cluster_arrive();\n" + W + """  for (int k = tid; k < (NQ + NKV) * 8; k += NT8) {""", 2)
rep("""  cluster_arrive();
  for (int k = tid; k < (NQ + NKV) * 8; k += H_NT) {""", "  cluster_arrive();\n" + W + """  for (int k = tid; k < (NQ + NKV) * 8; k += H_NT) {""")
T = '  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // the o-proj GEMV may start prefetching weights\n'
for sig in ("__global__ void __launch_bounds__(NTHR, 2) attn_kernel(Params p, int chunk) {\n",
            "__global__ void __launch_bounds__(NT8, 1) attn8_kernel(Params p, int chunk) {\n",
            "__global__ void __launch_bounds__(NT8, 1) attn8w_kernel(Params p, int chunk) {\n",
            "__global__ void __launch_bounds__(H_NT, OCC) attn8h_kernel(Params p, int chunk) {\n"):
    rep(sig, sig + T)
rep("""  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = C; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;""", """  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = C; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 2;""")
for a, b in (('"muse_layer_v55"', '"muse_layer_v56"'), ('"muse_layer_v55_attn"', '"muse_layer_v56_attn"'),
             ('"muse_layer_v55_moe"', '"muse_layer_v56_moe"')):
    rep(a, b)
open(OUT, "w").write(s)
print("wrote", OUT)
