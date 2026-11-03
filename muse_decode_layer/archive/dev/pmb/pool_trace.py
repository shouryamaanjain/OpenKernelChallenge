"""Isolated pooler (wgemmc) per-stage clock64 trace + ablations, read flush, local.
python dev/pmb/pool_trace.py sub.py T [variants]   variants: base, nomma, noesc, lean2 (nomma+noesc), trace (base + stamps)
trace: CTA 0 and CTA 77, both consumer warpgroups (thread 0 of each): per stage ii: t0 before full-wait, t1 landed,
t2 decoded, t3 mma issued (commit), t4 after wait<1>, t5 empty arrive done. Prints per-stage medians (cycles)."""
import os, sys, importlib.util, statistics, fcntl
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location("pm", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
T = int(sys.argv[2]) if len(sys.argv) > 2 else 1
VARS = (sys.argv[3] if len(sys.argv) > 3 else "base,trace").split(",")
src = m.CUDA_SRC


def rep(s, old, new):
    assert s.count(old) == 1, (s.count(old), old[:100])
    return s.replace(old, new)


src = "#ifdef PDG_TRACE\n__device__ long long g_pdg[8 * 64 * 8];\n#endif\n" + src
src = rep(src, "if (pcap && ii < nw0_) mbar_wait(smem_u32(&wfull[ii]), 0);\nmbar_wait(smem_u32(&full[slot]), (ii / S) & 1);\nconst unsigned char* tp = smem + slot * STG;\nct_decode(tp, warp, lane, A);\nconst uint32_t b0 = smem_u32(tp + CT_SLOT);",
           """if (pcap && ii < nw0_) mbar_wait(smem_u32(&wfull[ii]), 0);
#ifdef PDG_TRACE
const bool trc_ = (blockIdx.x == 0 || blockIdx.x == 77) && (tid & 127) == 0 && ii < 64;
const int tb_ = ((blockIdx.x ? 2 : 0) + (tid >> 7)) * 64 * 8 + ii * 8;
if (trc_) g_pdg[tb_ + 0] = clock64();
#endif
mbar_wait(smem_u32(&full[slot]), (ii / S) & 1);
#ifdef PDG_TRACE
if (trc_) g_pdg[tb_ + 1] = clock64();
#endif
const unsigned char* tp = smem + slot * STG;
#ifndef PDG_NOMMA
ct_decode(tp, warp, lane, A);
#endif
#ifdef PDG_TRACE
if (trc_) { asm volatile("" :: "r"(A[3][3]) : "memory"); g_pdg[tb_ + 2] = clock64(); }
#endif
const uint32_t b0 = smem_u32(tp + CT_SLOT);""")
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
#ifdef PDG_TRACE
if (trc_) g_pdg[tb_ + 3] = clock64();
#endif
wg_wait<1>();
#ifdef PDG_TRACE
if (trc_) g_pdg[tb_ + 4] = clock64();
#endif
#endif
if (ii > i0 && (tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(ii - 1) % S]));
#ifdef PDG_TRACE
if (trc_) g_pdg[tb_ + 5] = clock64();
#endif""")
src = rep(src, "for (int e = e0 + lane; e < e1; e += 32) {\nconst int4 r = esc[e];", "\n#ifdef PDG_NOESC\nif (0)\n#endif\nfor (int e = e0 + lane; e < e1; e += 32) {\nconst int4 r = esc[e];")
src += """
#ifdef PDG_TRACE
void pdg_read(torch::Tensor out) { cudaMemcpyFromSymbol(out.data_ptr<int64_t>(), g_pdg, sizeof(long long) * 8 * 64 * 8); }
#else
void pdg_read(torch::Tensor out) {}
#endif
"""
cpp = m.CPP_SRC + "\nvoid pdg_read(torch::Tensor out);\n"
flags = {"base": [], "nomma": ["-DPDG_NOMMA"], "noesc": ["-DPDG_NOESC"], "lean2": ["-DPDG_NOMMA", "-DPDG_NOESC"], "trace": ["-DPDG_TRACE"]}
dev = "cuda"
torch.manual_seed(0)
w = (torch.randn(4608, 8192, device=dev) / 90.5).to(torch.bfloat16)
pr_c = m._ct_compress(w)
nozi = torch.empty(0, device=dev, dtype=torch.int32)
noz = torch.empty(0, device=dev, dtype=torch.float32)
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
fsum = torch.zeros((), dtype=torch.float32, device=dev)
prew = int(os.environ.get("PREW_OVR", "-1"))
if prew < 0:
    prew = ((m._PREW_E if (m._BND4_ET and T <= m._BND4_ETT) else m._PREW) | (m._pc_field(T) << 8)
            | ((m._PSS if T <= 8 else (((m._PSS16 >> 2) & 3) if T <= 16 else (m._PSS16 & 3))) << 16)
            | ((m._WCMS if T > 8 else 0) << 20) | (m._XFIRST_C << 22))
exts = {}
for v in VARS:
    os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
    exts[v] = load_inline("pooltr_" + v, cpp_sources=cpp, cuda_sources=src, functions=["wgemmc", "pdg_read"],
                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + flags[v], extra_ldflags=["-lcublasLt"], verbose=False)
    print("built", v, flush=True)
h = (torch.randn(T, 8192, device=dev)).to(torch.bfloat16)
p = torch.zeros(T, 4096, device=dev); lg = torch.zeros(T, 256, device=dev)
with open("/work/.gpu.lock", "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    res = {v: [] for v in VARS}
    trs = []
    for rnd in range(30):
        for v in VARS:
            ext = exts[v]
            fsum.copy_(flush.sum()); p.zero_(); lg.zero_()
            a_, b_ = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a_.record(); ext.wgemmc(*pr_c, h, p, lg, 4608, 4096, 256, noz, prew, nozi); b_.record()
            torch.cuda.synchronize()
            if rnd >= 3:
                res[v].append(a_.elapsed_time(b_) * 1e3)
            if v == "trace" and rnd >= 3:
                tr = torch.zeros(8 * 64 * 8, dtype=torch.int64); ext.pdg_read(tr); trs.append(tr.view(8, 64, 8)[:4].clone())
    for v in VARS:
        print(f"T {T} {v:6s}: median {statistics.median(res[v]):6.2f} us (event incl. launch)", flush=True)
    if trs:
        names = ["wait->landed", "landed->decoded", "decoded->mma issued", "issued->wait1 done", "wait1->released", "released->next wait"]
        for who in range(4):
            print(f"-- CTA {'0' if who < 2 else '77'} WG {who % 2}: per-stage medians (cycles); stage count with data:", flush=True)
            rows = []
            for ii in range(64):
                vals = [t[who, ii] for t in trs]
                if int(vals[0][1]) == 0:
                    break
                d = []
                for t in vals:
                    t = [int(x) for x in t]
                    nxt = None
                    d.append([t[1] - t[0], t[2] - t[1], t[3] - t[2], t[4] - t[3], t[5] - t[4]])
                rows.append([statistics.median(x[j] for x in d) for j in range(5)])
            gaps_ = []
            for ii in range(len(rows) - 1):
                gaps_.append(statistics.median(int(t[who, ii + 1, 0]) - int(t[who, ii, 5]) for t in trs))
            print("   gap after stage (median cycles): " + " ".join(f"{g:.0f}" for g in gaps_), flush=True)
            print("   wait per stage (median cycles):  " + " ".join(f"{r[0]:.0f}" for r in rows), flush=True)
            spans = []
            for t in trs:
                tt = t[who].tolist()
                n_ = sum(1 for r in tt if r[1] != 0)
                if n_ == 0:
                    continue
                waits = sum(tt[i][1] - tt[i][0] for i in range(n_))
                busy = sum(tt[i][5] - tt[i][1] for i in range(n_))
                gaps = sum(tt[i + 1][0] - tt[i][5] for i in range(n_ - 1))
                spans.append((tt[n_ - 1][5] - tt[0][0], waits, busy, gaps, tt[0][1] - tt[0][0], max(tt[i][1] - tt[i][0] for i in range(n_))))
            if spans:
                sp = [statistics.median(x[j] for x in spans) for j in range(6)]
                print(f"   per-CTA totals (cycles, median over runs): span {sp[0]:.0f}  waits {sp[1]:.0f}  busy {sp[2]:.0f}  between-stage {sp[3]:.0f}  first-wait {sp[4]:.0f}  max single wait {sp[5]:.0f}", flush=True)
            tot = [statistics.median(r[j] for r in rows[8:-2]) for j in range(5)] if len(rows) > 12 else []
            if tot:
                print("   steady median: " + "  ".join(f"{names[j]} {tot[j]:6.0f}" for j in range(5)) + f"  | sum {sum(tot):.0f}", flush=True)
