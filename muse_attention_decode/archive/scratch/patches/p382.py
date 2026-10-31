# p382: cluster co-residency tables queried at run time (cudaOccupancyMaxActiveClusters on a probe kernel) instead of
# the H100's hard-coded counts; the fixed launch shapes that sit at the H100's limits (decode1 full 14 x 16 at 2/SM,
# verify1 full 2 x 15 x 4 at 1/SM, decode16 sliding 16 x 8) fall back to the generic splits when a GPU has less GPC room
# (a cluster that does not co-reside would run in a second wave).
import sys, re
src, dst, mod = sys.argv[1:4]
s = open(src).read()
m = re.search(r'load_inline\("([^"]+)"', s)
s = s.replace(m.group(0), f'load_inline("{mod}"')

# CUDA: probe kernel + host query (appended at the end of CUDA_SRC, before the closing quotes of the raw string)
cuda_add = r'''
// ---------------------------------------------------------------- co-resident clusters (occupancy API, per GPU)
__global__ void __launch_bounds__(128, 2) occ_probe_kernel(int* out) {
  extern __shared__ int occ_sm[];
  if (threadIdx.x == 0 && out) out[blockIdx.x] = occ_sm[0];
}
std::vector<int64_t> cluster_caps() {   // [c - 1] at 1 CTA/SM (120 KB smem), [16 + c - 1] at 2 CTAs/SM (100 KB), c = 1..16
  std::vector<int64_t> r;
  cudaFuncSetAttribute(occ_probe_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  for (int per = 1; per <= 2; per++) {
    const int smem = per == 1 ? 120 * 1024 : 100 * 1024;
    cudaFuncSetAttribute(occ_probe_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    for (int c = 1; c <= 16; c++) {
      cudaLaunchConfig_t cfg = {};
      cfg.gridDim = dim3(c * 32, 1, 1);
      cfg.blockDim = dim3(128, 1, 1);
      cfg.dynamicSmemBytes = smem;
      cudaLaunchAttribute at[1];
      at[0].id = cudaLaunchAttributeClusterDimension;
      at[0].val.clusterDim.x = c; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
      cfg.attrs = at; cfg.numAttrs = 1;
      int n = 0;
      if (cudaOccupancyMaxActiveClusters(&n, (void*)occ_probe_kernel, &cfg) != cudaSuccess) { cudaGetLastError(); n = -1; }
      r.push_back(n);
    }
  }
  return r;
}
'''
marker = '\n"""\n\nCPP_SRC = """'
assert s.count(marker) == 1, "marker"
s = s.replace(marker, cuda_add + marker)
# CPP declaration + exported function
old_cpp_end = '''                torch::Tensor inv_freq, torch::Tensor out, int64_t B, int64_t Hq, int64_t Hkv, double qk_scale);
"""
'''
assert s.count(old_cpp_end) == 1, "cpp end"
s = s.replace(old_cpp_end, '''                torch::Tensor inv_freq, torch::Tensor out, int64_t B, int64_t Hq, int64_t Hkv, double qk_scale);
std::vector<int64_t> cluster_caps();
"""
''')
s = s.replace('functions=["run", "run_lean8s"]', 'functions=["run", "run_lean8s", "cluster_caps"]')
assert s.count('"cluster_caps"]') == 1

# Python: tables from the GPU on first use
old_k = '''def kernel_fn(data: Inputs) -> torch.Tensor:
    cfg = data["config"]
'''
assert s.count(old_k) == 1
s = s.replace(old_k, '''_CAPS = None


def _caps():
    """Co-resident clusters of c CTAs on this GPU (c = 1..16) at 1 and 2 CTAs per SM; the split tables follow them."""
    global _CAPS
    if _CAPS is None:
        r = list(_module().cluster_caps())
        c1 = {c: r[c - 1] for c in range(1, 17)}
        c2 = {c: r[16 + c - 1] for c in range(1, 17)}
        if min(c1.values()) > 0 and min(c2.values()) > 0:   # only ever lowered: the tuned shapes stay where they fit
            for c in MAX_CLUSTERS:
                MAX_CLUSTERS[c] = min(MAX_CLUSTERS[c], c2[c])
            for c in MAX_CLUSTERS_L1:
                MAX_CLUSTERS_L1[c] = min(MAX_CLUSTERS_L1[c], c2[c])
            for c in MAX_CLUSTERS_H[2]:
                MAX_CLUSTERS_H[2][c] = min(MAX_CLUSTERS_H[2][c], c2[c])
            for c in MAX_CLUSTERS_H[1]:
                MAX_CLUSTERS_H[1][c] = min(MAX_CLUSTERS_H[1][c], c1[c])
        else:   # query failed: keep the built-in (H100) tables
            c1 = dict(MAX_CLUSTERS_H[1]); c2 = dict(MAX_CLUSTERS_L1)
        _CAPS = (c1, c2)
    return _CAPS


def kernel_fn(data: Inputs) -> torch.Tensor:
    cfg = data["config"]
    caps1, caps2 = _caps()
''')
# guards on the fixed shapes
old = '''    elif length == 1 and cfg["window"] and batch == 16 and SL1_C16:
        K, C = 1, SL1_C16
'''
assert s.count(old) == 1
s = s.replace(old, '''    elif length == 1 and cfg["window"] and batch == 16 and SL1_C16 and caps2.get(SL1_C16, 0) >= batch * ngrp:
        K, C = 1, SL1_C16
''')
old = '''    elif length == 8 and batch == 1:
        K, C = HEADF_K, HEADF_C
        occ, headf = 1, True
'''
assert s.count(old) == 1
s = s.replace(old, '''    elif length == 8 and batch == 1:
        K, C = HEADF_K, HEADF_C
        if caps1.get(C, 0) < K * hkv:   # fewer co-resident clusters of C: the most that fit (generic instance)
            K = max(1, caps1.get(C, 0) // hkv)
        occ, headf = 1, True
''')
old = '''    elif length == 1 and cfg["window"] and ONEH_B1 and batch * ngrp == 1 and SPLIT is None:
        K, C, oneh = 1, 16, True
'''
assert s.count(old) == 1
s = s.replace(old, '''    elif length == 1 and cfg["window"] and ONEH_B1 and batch * ngrp == 1 and SPLIT is None and caps2.get(16, 0) >= hkv:
        K, C, oneh = 1, 16, True
''')
old = '''    elif length == 1 and not cfg["window"] and batch * ngrp == 1 and SPLIT is None:
        K, C = D1F_K, D1F_C
'''
assert s.count(old) == 1
s = s.replace(old, '''    elif length == 1 and not cfg["window"] and batch * ngrp == 1 and SPLIT is None and caps2.get(D1F_C, 0) >= D1F_K:
        K, C = D1F_K, D1F_C
''')
old = '''    elif length == 8 and cfg["window"] and batch in SLIDE8_C and SPLIT is None:
        K, C, occ = 1, SLIDE8_C[batch], 1
'''
assert s.count(old) == 1
s = s.replace(old, '''    elif length == 8 and cfg["window"] and batch in SLIDE8_C and SPLIT is None and caps1.get(SLIDE8_C[batch], 0) >= batch * hkv:
        K, C, occ = 1, SLIDE8_C[batch], 1
''')
old = '''    if (LEAN_V1S and length == 8 and cfg["window"] == 2048 and batch == 1 and page == 1 and hkv == 2 and hq == 16
            and cfg["rope_theta"]):'''
assert s.count(old) == 1
s = s.replace(old, '''    if (LEAN_V1S and length == 8 and cfg["window"] == 2048 and batch == 1 and page == 1 and hkv == 2 and hq == 16
            and cfg["rope_theta"] and caps1.get(16, 0) >= 4):''')
open(dst, "w").write(s)
print("wrote", dst)
