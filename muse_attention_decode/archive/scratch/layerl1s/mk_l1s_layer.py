# Layer patch: lean1s (the attention session's decode-1 sliding kernel, VAR 3) for the layer's d1 s, PDL edition, in the LV module.
# Pre-wait (no qkv dependence): length, scales, page-table entries, RoPE sincos, K/V row loads into registers, the f16 key/value
# tiles, the owners' rx mbarrier + cluster arrive.  Post-wait: query fragments, gate, new key/value rows (L2 hits), then the
# unchanged compute / 8-warp merge / DSMEM push / owner finalize.  Host: MUSE_L1S (default 1) routes B = 1, L = 1, window 2048,
# page 1, 16 / 2 heads, theta 5e5, bf16 qkv to lv::lean1s_kernel; otherwise unchanged.  LV module renamed (_l1s).
# usage: python3 mk_l1s_layer.py <layer file> <attention file with lean1s> <out>
import re, sys
lay = open(sys.argv[1]).read()
att = open(sys.argv[2]).read()

# ---- 1. the kernel source from the attention file (constants + template), VAR fixed at 3 by the launcher
k0 = att.index("constexpr int L1_KS = 144;")
k1 = att.index("template <int VAR>   // bit 0: two independent QK accumulators per n-tile; bit 1: fixed-reference merges;", k0)
k2 = att.index("\n}\n", att.index("lean1s_kernel(Params p) {", k1)) + 3
consts = att[k0:k1]
kern = att[k1:k2]


def rep(s, old, new, count=1):
    n = s.count(old)
    assert n == count, (n, old[:120])
    return s.replace(old, new)


# drop the TLB / bulk page-table warm options (not used at VAR 3; keep the source small)
kern = rep(kern, "  if (VAR & 6144) tlb_warm<(VAR & 2048) != 0>(p, 1, 2, tid);\n", "")
pt0 = kern.index("  if (PTB && tid == 0) {")
pt1 = kern.index("  }\n", pt0) + 4
kern = kern[:pt0] + kern[pt1:]
kern = rep(kern, "  constexpr bool PTB = (VAR & 64) != 0;\n", "")
# move the qkv-dependent loads after the PDL wait: query words, gate, new key/value rows
q0 = kern.index("  uint32_t qw[4][2];\n")
q1 = kern.index("  const float fr = __ldg(p.inv_freq + lane);\n")
qload = kern[q0:q1]
kern = kern[:q0] + kern[q1:]
g0 = kern.index("  uint4 gv = make_uint4(0, 0, 0, 0);\n")
g1 = kern.index("  uint4 nv = make_uint4(0, 0, 0, 0);\n")
gload = kern[g0:g1]
kern = kern[:g0] + kern[g1:]
n0 = kern.index("  uint4 nv = make_uint4(0, 0, 0, 0);\n")
n1 = kern.index("  // ---- 2. keys:")
nvblk = kern[n0:n1]
nv_load = "    nv = __ldg(reinterpret_cast<const uint4*>(qrow + 16 * 64 + (l16 >> 3) * 2 * 64 + kh * 64 + (l16 & 7) * 8));\n"
assert nvblk.count(nv_load) == 1
nvblk_pre = nvblk.replace(nv_load, "")          # cache row pre-wait (an input); nv after the wait
kern = kern[:n0] + nvblk_pre + kern[n1:]
# the gate sigmoid block (uses gv) goes after the wait too
s0 = kern.index("  if (owner && warp == 1 && lane < 8) {   // sigmoid(gate) -> f16\n")
s1 = kern.index("  cluster_arrive();\n", s0)
sig = kern[s0:s1]
kern = kern[:s0] + kern[s1:]
# f16 tiles (section 4) move before the wait: cut it and re-insert after cluster_arrive
t0 = kern.index("  // ---- 4. the warp's gathered rows as f16 tiles (read only by this warp)\n")
t1 = kern.index("  __syncwarp();\n\n  // ---- 5.", t0)
tiles = kern[t0:t1]
kern = kern[:t0] + kern[t1:]
wait = '  asm volatile("griddepcontrol.wait;" ::: "memory");\n'
# the layer's sliding L = 1 path triggers its dependents (the o-proj's pre-wait W prefetch) right after the prologue gathers
# are ISSUED (ltrig 1), before the PDL wait: do the same right after the K/V register loads are issued
kern = rep(kern, "  if (tid == 0 && owner) {   // the merge's transaction barrier: 16 sources x (128 + 8) B\n",
           '  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n'
           "  if (tid == 0 && owner) {   // the merge's transaction barrier: 16 sources x (128 + 8) B\n")
nv_post = ("  if (xn) {\n    const int l16 = lane & 15;\n" + nv_load + "  }\n")
kern = rep(kern, "  cluster_arrive();\n\n  // ---- 3. query fragments",
           "  cluster_arrive();\n" + tiles + wait + qload + gload + nv_post + sig + "\n  // ---- 3. query fragments")
kern = kern.replace("__global__ void __launch_bounds__(L1_NT, 1) lean1s_kernel(Params p) {",
                    "__global__ void __launch_bounds__(L1_NT, 1) lean1s_kernel(Params p) {", 1)
# ---- fold VAR = 3 (split QK accumulators + fixed-reference merges; st.async pushes, register gathers, B = 1): smaller source,
# and no references to helpers the LV module lacks (cp.async staging, bulk DSMEM pushes)
def cut(s, a, b, keep=""):
    i = s.index(a); j = s.index(b, i) + len(b)
    assert s.count(a) == 1, a[:80]
    return s[:i] + keep + s[j:]
kern = rep(kern, "  uint8_t* STG = reinterpret_cast<uint8_t*>(rxbar + 2);              // VAR & 4: [8 rows][144 B] outgoing messages\n", "")
kern = rep(kern, "  uint8_t* KVS = STG + 8 * 144;                                       // VAR & 8: [256 threads][4 x 16 B] fp8 staging (K0, V0, K1, V1)\n", "")
kern = rep(kern, "  const int kh = (VAR & 8192) ? (int)(blockIdx.y & 1) : (int)blockIdx.y;\n", "  const int kh = (int)blockIdx.y;\n")
kern = rep(kern, "  const int b = (VAR & 8192) ? (int)(blockIdx.y >> 1) : 0;   // VAR 8192: batched (request blockIdx.y / 2); else B = 1 folded\n", "  constexpr int b = 0;\n")
kern = rep(kern, "  const uint32_t kvs = smem_u32(KVS) + tid * 64;\n", "")
kern = cut(kern, "    if (VAR & 8) {   // zero-filled (src-size 0) for slots outside the cache\n", "    } else if (ent[i] >= 0) {\n", "    if (ent[i] >= 0) {\n")
kern = rep(kern, "  if (VAR & 8) cp_commit();\n", "")
kern = rep(kern, "16u * ((VAR & 4) ? 144u : 136u)", "16u * 136u")
kern = cut(kern, "  if (VAR & 8) {   // this thread's own copies landed (no cross-lane dependency)\n", "    }\n  }\n")
kern = rep(kern, "(c < 2 || !(VAR & 1)) ? sc[0] : sx[0]", "c < 2 ? sc[0] : sx[0]")
kern = rep(kern, "(c < 2 || !(VAR & 1)) ? sc[1] : sx[1]", "c < 2 ? sc[1] : sx[1]")
kern = rep(kern, "  if (VAR & 2) {   // fixed reference (bounded logits): the warp's partial in units of 2^OFFSET; empty rows (m = -inf) weigh 0\n", "  {   // fixed reference (bounded logits): the warp's partial in units of 2^OFFSET; empty rows (m = -inf) weigh 0\n")
kern = rep(kern, "(VAR & 2) ? make_float2(l, 0.f) : make_float2(m, l)", "make_float2(l, 0.f)")
kern = rep(kern, "    float a0 = 0.f, a1 = 0.f, L = 0.f, M = 0.f;\n    if (VAR & 2) {\n", "    float a0 = 0.f, a1 = 0.f, L = 0.f;\n    {\n")
kern = cut(kern, "    } else {\n      float2 ml[8];\n", "        a0 = fmaf(w, v.x, a0); a1 = fmaf(w, v.y, a1); L = fmaf(w, ml[k].y, L);\n      }\n    }\n", "    }\n")
kern = cut(kern, "    if (VAR & 4) {   // one 144-byte bulk message per row: [64 f16 dims][weight or (m, l)][pad]\n", "    } else {\n", "    {\n")
kern = rep(kern, "(VAR & 2) ? L : M, (VAR & 2) ? 0.f : L, bar", "L, 0.f, bar")
kern = rep(kern, "    if ((VAR & 4) && lane == 0) asm volatile(\"cp.async.bulk.wait_group.read 0;\\n\" ::: \"memory\");   // the message was read\n", "")
kern = rep(kern, "(VAR & 4) ? *reinterpret_cast<const float2*>(RXd + s2 * 144 + 128) : RXml[s2]", "RXml[s2]")
kern = rep(kern, "(VAR & 2) ? ml.x : ml.y * ex2(ml.x - OFFSET)", "ml.x")
kern = rep(kern, "RXd + s2 * ((VAR & 4) ? 144 : 128) + 4 * lane", "RXd + s2 * 128 + 4 * lane")
kern = "\n".join(l.split("//")[0].rstrip() for l in kern.splitlines() if l.split("//")[0].strip()) + "\n"   # strip comments
consts = "\n".join(l.split("//")[0].rstrip() for l in consts.splitlines() if l.split("//")[0].strip()) + "\n"
assert "VAR" not in kern.replace("template <int VAR>", ""), [l for l in kern.splitlines() if "VAR" in l][:5]
consts = rep(consts, "constexpr int L1_SMEM = 2 * L1_KS * 128 + 16 * 144 + 16 * 8 + 8 * 8 * L1_MS * 4 + 64 * 8 + 32 * 4 + 16 + 8 * 144 + 256 * 64;",
             "constexpr int L1_SMEM = 2 * L1_KS * 128 + 16 * 144 + 16 * 8 + 8 * 8 * L1_MS * 4 + 64 * 8 + 32 * 4 + 16;")
src = "namespace lv {\n" + consts + kern + "}  // namespace lv\n"

host = r'''
void run_lean1s(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc,
torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
torch::Tensor inv_freq, torch::Tensor out, double qk_scale) {
lv::Params p = {};
p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.seq_lens = seq_lens.data_ptr<int>();
p.page_table = page_table.data_ptr<int>();
p.cache_loc = cache_loc.data_ptr<int64_t>();
p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
p.k_scale = k_scale.data_ptr<float>();
p.v_scale = v_scale.data_ptr<float>();
p.inv_freq = inv_freq.data_ptr<float>();
p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.B = 1; p.Hq = 16; p.Hkv = 2; p.qkv_stride = qkv.size(-1); p.max_pages = page_table.size(1);
p.qk_scale = (float)qk_scale;
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(16, 2, 1);
cfg.blockDim = dim3(lv::L1_NT, 1, 1);
cfg.dynamicSmemBytes = lv::L1_SMEM;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute at[2];
at[0].id = cudaLaunchAttributeClusterDimension;
at[0].val.clusterDim.x = 16; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[1].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = at;
cfg.numAttrs = 2;
auto kern = lv::lean1s_kernel<3>;
cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)lv::L1_SMEM);
cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
cudaLaunchKernelEx(&cfg, kern, p);
}
'''
# ---- 2. into the layer's LV module
anchor = "void run_lean8s(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc,\ntorch::Tensor k_cache"
assert lay.count(anchor) == 1, lay.count(anchor)
lay = lay.replace(anchor, src + anchor)
endlv = lay.index('"""\nLV_CPP = """')
lay = lay[:endlv] + host + lay[endlv:]
lay = rep(lay, 'LV_CPP = """\n', 'LV_CPP = """\nvoid run_lean1s(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out, double qk_scale);\n')
lay = rep(lay, 'functions=["run_lean8s"]', 'functions=["run_lean8s", "run_lean1s"]')
lay = rep(lay, '"muse_layer_v338_lv_fxs"', '"muse_layer_v338_lv_l1s"')
lay = rep(lay, '_LV8_VAR = int(os.environ.get("MUSE_LV8_VAR", "3"))\n',
          '_LV8_VAR = int(os.environ.get("MUSE_LV8_VAR", "3"))\n_L1S = int(os.environ.get("MUSE_L1S", "1"))\n')
disp = "    elif (_LV8 and L == 8 and window == 2048 and B == 1 and ps == 1 and cfg[\"num_q_heads\"] == 16 and cfg[\"num_kv_heads\"] == 2\n"
assert lay.count(disp) == 1
lay = lay.replace(disp,
    "    elif (_L1S and L == 1 and window == 2048 and B == 1 and ps == 1 and cfg[\"num_q_heads\"] == 16 and cfg[\"num_kv_heads\"] == 2\n"
    "          and cfg[\"rope_theta\"] == 500000.0 and qkv_bf.dtype == torch.bfloat16):\n"
    "        _lv_mod().run_lean1s(qkv_bf, data[\"seq_lens\"], data[\"page_table\"], data[\"cache_loc\"], data[\"k_cache\"], data[\"v_cache\"],\n"
    "                             data[\"k_scale\"], data[\"v_scale\"], st[\"inv_freq\"], og, cfg[\"sm_scale\"] * cfg[\"qk_scale_factor\"])\n" + disp)
open(sys.argv[3], "w").write(lay)
print("wrote", sys.argv[3], len(lay), "bytes (lean1s source", len(src), "+ host", len(host), ")")
