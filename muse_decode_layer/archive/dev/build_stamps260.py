"""Diagnostic build: per-CTA entry / exit stamps (globaltimer) for every kernel of the layer's T <= 8 chain, as an event
log per CUDA module (kernel id, CTA, entry ns, exit ns; the last thread of a CTA to leave writes the exit). Exports
<mod>_events(out) (copies and resets the log). usage: python build_stamps.py layer.py out.py"""
import re, sys

SRC, OUT = sys.argv[1:3]
s = open(SRC).read()

MODS = {   # source var -> (prefix, kernels in kernel-id order, cpp var, python module function name list marker)
    "UK_SRC": ("uk", ["kern"], "UK_CPP", 'functions=["rd_run", "wq_run", "uk_set_carve"]'),
    "ATTN_SRC": ("at", ["attn_kernel", "attn8g_kernel", "attn8g3_kernel", "attn8q_kernel"], "ATTN_CPP", 'functions=["attn_run"]'),
    "CUDA_SRC": ("mn", ["wgemm_kernel", "wgemmc_kernel", "bnd4_kernel", "moeprep_kernel", "bnd5_kernel", "opk_kernel", "moeprep_abs_kernel"], "CPP_SRC", None),
    "MOE8_SRC": ("m8", ["moe8_kernel", "moe8c_kernel"], "MOE8_CPP", None),
    "MOE_SRC": ("mo", ["moe_kernel"], "MOE_CPP", 'functions=["moe_forward"]'),
    "PJ_SRC": ("pj", ["kern"], "PJ_CPP", 'functions=["sk16_run", "mk_run", "sk18_run", "pj_set_carve"]'),
}

GUARD = r"""
#include <cuda_runtime.h>
#include <stdint.h>
__device__ unsigned long long g_ev_{p}[65536 * 4];
__device__ unsigned int g_evn_{p};
struct StampGuard_{p} {{
  unsigned long long t0; int kid; unsigned* cnt;
  __device__ __forceinline__ StampGuard_{p}(int k, unsigned* c) : kid(k), cnt(c) {{
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) *cnt = 0;
    __syncthreads();
  }}
  __device__ __forceinline__ ~StampGuard_{p}() {{
    const unsigned nt = blockDim.x * blockDim.y * blockDim.z;
    if (atomicAdd(cnt, 1u) == nt - 1) {{
      unsigned long long t1; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
      const unsigned i = atomicAdd(&g_evn_{p}, 1u);
      if (i < 65536) {{
        g_ev_{p}[i * 4 + 0] = t0; g_ev_{p}[i * 4 + 1] = t1; g_ev_{p}[i * 4 + 2] = (unsigned long long)kid;
        g_ev_{p}[i * 4 + 3] = (unsigned long long)(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z));
      }}
    }}
  }}
}};
"""
EXPORT = r"""
void {p}_events(torch::Tensor out) {{
  unsigned n = 0;
  cudaMemcpyFromSymbol(&n, g_evn_{p}, sizeof(n));
  if (n > 65536) n = 65536;
  out.zero_();
  if (n) cudaMemcpyFromSymbol(out.data_ptr(), g_ev_{p}, sizeof(unsigned long long) * 4 * n);
  const unsigned z = 0;
  cudaMemcpyToSymbol(g_evn_{p}, &z, sizeof(z));
}}
"""


def body_open(a, start):
    """index just after the '{' that opens the function whose '__global__' is at start"""
    k = a.index("(", start)
    depth = 0
    while True:
        c = a[k]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                break
        k += 1
    return a.index("{", k) + 1


for var, (p, kerns, cpp, fn_marker) in MODS.items():
    m = re.search(r'^' + var + r'\s*=\s*r?"""', s, re.M)
    j = s.index('"""', m.end())
    a = s[m.end():j]
    # kernels, last first (indices stay valid)
    sites = []
    for kid, nm in enumerate(kerns):
        for mm in re.finditer(r'__global__[^;{]*?\b' + nm + r'\s*\(', a):
            sites.append((mm.start(), kid))
    assert sites, (var, kerns)
    for st, kid in sorted(sites, reverse=True):
        k = body_open(a, st)
        a = a[:k] + f"\n  __shared__ unsigned sg_cnt_{p}_; StampGuard_{p} sg_{p}_({kid}, &sg_cnt_{p}_);\n" + a[k:]
    # guard definition before the first kernel-bearing namespace / first __global__ at global scope: put it at the top
    a = GUARD.format(p=p) + a + EXPORT.format(p=p)
    s = s[:m.end()] + a + s[j:]
    # declaration + export
    mc = re.search(r'^' + cpp + r'\s*=\s*r?"""', s, re.M)
    if mc:
        jc = s.index('"""', mc.end())
        s = s[:jc] + f"\nvoid {p}_events(torch::Tensor out);\n" + s[jc:]
    else:
        mc = re.search(r'^' + cpp + r'\s*=\s*"', s, re.M)
        assert mc, cpp
        raise SystemExit(f"{cpp}: unexpected form")
    print(var, len(sites), "kernel sites")

# module function lists
def add_fn(old_marker, fn):
    global s
    assert s.count(old_marker) >= 1, old_marker
    s = s.replace(old_marker, old_marker[:-1] + f', "{fn}"]', 1)


add_fn('functions=["rd_run", "wq_run", "uk_set_carve"]', "uk_events")
add_fn('functions=["attn_run"]', "at_events")
add_fn('functions=["moe_forward"]', "mo_events")
add_fn('functions=["sk16_run", "mk_run", "sk18_run", "pj_set_carve"]', "pj_events")
# main module and moe8: find their load_inline function lists
for fn, var in (("mn_events", "CUDA_SRC"), ("m8_events", "MOE8_SRC")):
    m = re.search(r'cuda_sources=' + var + r',\s*functions=\[([^\]]*)\]', s)
    assert m, var
    s = s[:m.end() - 1] + f', "{fn}"' + s[m.end() - 1:]
s = re.sub(r'"muse_layer_v(\d+)', r'"muse_layer_stmp\1', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
