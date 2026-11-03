"""Isolated pooler (wgemmc) ablations, read flush (judge-style), local: python dev/pmb/pool_abl.py sub.py [T list] [variants]
variants (comma): base, nomma (consumers wait/release stages only), noesc (no escape corrections), nodrain (no partial-sum
drains), lean (all three). DIAGNOSTIC builds (wrong results). Prints median kernel time + effective TB/s (57.2 MB)."""
import os, sys, importlib.util, statistics, fcntl
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location("pm", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
Ts = [int(t) for t in (sys.argv[2] if len(sys.argv) > 2 else "1,16").split(",")]
VARS = (sys.argv[3] if len(sys.argv) > 3 else "base,nomma,noesc,nodrain,lean").split(",")
src = m.CUDA_SRC


def rep(s, old, new):
    assert s.count(old) == 1, (s.count(old), old[:100])
    return s.replace(old, new)


# ablation hooks (compile-time macros)
src = "#ifdef PDG_TRACE\n__device__ long long g_pdg[8 * 64 * 8];\n#endif\n" + src
src = rep(src, "if (pcap && ii < nw0_) mbar_wait(smem_u32(&wfull[ii]), 0);\nmbar_wait(smem_u32(&full[slot]), (ii / S) & 1);",
          "if (pcap && ii < nw0_) mbar_wait(smem_u32(&wfull[ii]), 0);\n"
          "#ifdef PDG_TRACE\nconst bool trc_ = (blockIdx.x == 0 || blockIdx.x == 77) && (tid & 127) == 0 && ii < 64;\nconst int tb_ = ((blockIdx.x ? 4 : 0) + (tid >> 7)) * 64 * 8 + ii * 8;\nif (trc_) g_pdg[tb_ + 0] = clock64();\n#endif\n"
          "mbar_wait(smem_u32(&full[slot]), (ii / S) & 1);\n#ifdef PDG_TRACE\nif (trc_) g_pdg[tb_ + 1] = clock64();\n#endif")
src = rep(src, "ct_decode(tp, warp, lane, A);\nconst uint32_t b0 = smem_u32(tp + CT_SLOT);",
          "\n#ifndef PDG_NOMMA\nct_decode(tp, warp, lane, A);\n#endif\nconst uint32_t b0 = smem_u32(tp + CT_SLOT);")
src = rep(src, "ct_decode(tp, warp, lane, A);\nconst uint32_t b0 = smem_u32(tp + CT_SLOT);", "ct_decode(tp, warp, lane, A);\n#ifdef PDG_TRACE\nif (trc_) g_pdg[tb_ + 2] = clock64();\n#endif\nconst uint32_t b0 = smem_u32(tp + CT_SLOT);")
src = rep(src, """wg_fence();
#pragma unroll
for (int k = 0; k < 4; k++) wgmma_rs<TN>(d, A[k], make_desc_k(b0 + k * 32));
wg_commit();
wg_wait<1>();
if (ii > i0 && (tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(ii - 1) % S]));""", """
#ifndef PDG_NOMMA
wg_fence();
#pragma unroll
for (int k = 0; k < 4; k++) wgmma_rs<TN>(d, A[k], make_desc_k(b0 + k * 32));
wg_commit();
wg_wait<1>();
#endif
if (ii > i0 && (tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(ii - 1) % S]));""")
src = rep(src, "for (int e = e0 + lane; e < e1; e += 32) {\nconst int4 r = esc[e];", "\n#ifdef PDG_NOESC\nif (0)\n#endif\nfor (int e = e0 + lane; e < e1; e += 32) {\nconst int4 r = esc[e];")
src = rep(src, "if (n1 > 0) fl_drain<TN>(fl, n1 - ((cdr_ && n2 == 0) ? 1 : 0), out0, out1, T, N0, N1, lane);",
          "\n#ifndef PDG_NODRAIN\nif (n1 > 0) fl_drain<TN>(fl, n1 - ((cdr_ && n2 == 0) ? 1 : 0), out0, out1, T, N0, N1, lane);\n#endif\n")
src = rep(src, "if (n2 > 0) fl_drain<TN>(fl, n2 - (cdr_ ? 1 : 0), out0, out1, T, N0, N1, lane, ~0ull, n1);",
          "\n#ifndef PDG_NODRAIN\nif (n2 > 0) fl_drain<TN>(fl, n2 - (cdr_ ? 1 : 0), out0, out1, T, N0, N1, lane, ~0ull, n1);\n#endif\n")
flags = {"base": [], "nomma": ["-DPDG_NOMMA"], "noesc": ["-DPDG_NOESC"], "nodrain": ["-DPDG_NODRAIN"], "lean2": ["-DPDG_NOMMA", "-DPDG_NOESC"],
         "lean": ["-DPDG_NOMMA", "-DPDG_NOESC", "-DPDG_NODRAIN"]}
dev = "cuda"
torch.manual_seed(0)
w = (torch.randn(4608, 8192, device=dev) / 90.5).to(torch.bfloat16)
pr_c = m._ct_compress(w)
nozi = torch.empty(0, device=dev, dtype=torch.int32)
noz = torch.empty(0, device=dev, dtype=torch.float32)
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
fsum = torch.zeros((), dtype=torch.float32, device=dev)
from torch.profiler import profile, ProfilerActivity


def prew_for(T):
    return ((m._PREW_E if (m._BND4_ET and T <= m._BND4_ETT) else m._PREW) | (m._pc_field(T) << 8)
            | ((m._PSS if T <= 8 else (((m._PSS16 >> 2) & 3) if T <= 16 else (m._PSS16 & 3))) << 16)
            | ((m._WCMS if T > 8 else 0) << 20) | (m._XFIRST_C << 22))


exts = {}
for v in VARS:
    os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
    exts[v] = load_inline("poolabl_" + v, cpp_sources=m.CPP_SRC, cuda_sources=src, functions=["wgemmc"],
                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + flags[v], extra_ldflags=["-lcublasLt"], verbose=False)
    print("built", v, flush=True)
with open("/work/.gpu.lock", "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    for T in Ts:
        h = (torch.randn(T, 8192, device=dev)).to(torch.bfloat16)
        p = torch.zeros(T, 4096, device=dev); lg = torch.zeros(T, 256, device=dev)
        prew = prew_for(T)
        res = {}
        for rnd in range(2):
            for v in VARS:
                ext = exts[v]
                for _ in range(3):
                    ext.wgemmc(*pr_c, h, p, lg, 4608, 4096, 256, noz, prew, nozi)
                torch.cuda.synchronize()
                with profile(activities=[ProfilerActivity.CUDA]) as prof:
                    for r in range(40):
                        fsum.copy_(flush.sum()); p.zero_(); lg.zero_()
                        ext.wgemmc(*pr_c, h, p, lg, 4608, 4096, 256, noz, prew, nozi)
                    torch.cuda.synchronize()
                d = [e.device_time for e in prof.events() if e.device_type.name == "CUDA" and "wgemmc" in e.name][5:]
                res.setdefault(v, []).extend(d)
        for v in VARS:
            md = statistics.median(res[v])
            print(f"T {T:3d} {v:8s}: median {md:6.2f} us  ({57.2e-3 / (md * 1e-6) * 1e-3:.2f} TB/s)", flush=True)
