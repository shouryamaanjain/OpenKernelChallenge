"""Local d1 tail stamps: moe8 exits -> z-mode unpooler (wgemm ZM) -> bnd4z, on one globaltimer clock.
usage (container): python3 tail_local.py /work/muse_decode_layer/sub_final61b.py [d1s,d1f]  (holds /work/.gpu.lock)
Swaps a stamped copy of the layer's main module (CUDA_SRC + TZ stamps) and the probe's traced moe8 into the layer,
graph-replays kernel_fn with a 256 MB flush before each replay, prints per-stamp min / med / max over CTAs (us after
the last moe8 CTA exit), median over REPS replays."""
import os, sys, math, statistics, importlib.util, fcntl, time
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import reference as ref
from torch.utils.cpp_extension import load_inline

LAY = sys.argv[1]
shapes = (sys.argv[2] if len(sys.argv) > 2 else "d1s,d1f").split(",")
REPS = int(os.environ.get("REPS", "24"))
dev = "cuda"
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev, router_seed=7566792160692502263)
os.environ["MUSE_M8P"] = "0"
spec = importlib.util.spec_from_file_location("taillay", LAY)
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
st = L.prepare(w)

def rep1(t, a, b):
    assert t.count(a) == 1, (t.count(a), a[:90])
    return t.replace(a, b)

cu = L.CUDA_SRC
cu = rep1(cu, "DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }",
          "DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\n"
          "__device__ unsigned long long g_tz[160 * 16];\n"
          "DEV unsigned long long tz_now() { unsigned long long t; asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(t)); return t; }\n"
          "#define TZ(b, s) do { g_tz[(b) * 16 + (s)] = tz_now(); } while (0)\n")
# --- unpooler (wgemm ZM): entry, warp 8 after wait / z loaded / B tiles done, consumers after wait / last flush, warp 9 drained
w0_ = cu.index("__global__ void __launch_bounds__(320, 1)\nwgemm_kernel(")
w1_ = cu.index("static void make_map_rows(", w0_)
wk = cu[w0_:w1_]
wk = rep1(wk, """const int npre_ = nu < S ? nu : S, nw0_ = npre_ < (prew & 0xff) ? npre_ : (prew & 0xff);
constexpr bool zm = ZM;""", """const int npre_ = nu < S ? nu : S, nw0_ = npre_ < (prew & 0xff) ? npre_ : (prew & 0xff);
constexpr bool zm = ZM;
if (ZM && threadIdx.x == 0) TZ(blockIdx.x, 0);""")
wk = rep1(wk, """PDL_WAIT();
if (lane == 0) PDL_TRIGGER();
const int idc = c < T ? __ldcg(zids + c) : -1;""", """PDL_WAIT();
if (lane == 0) PDL_TRIGGER();
if (lane == 0) TZ(blockIdx.x, 1);
const int idc = c < T ? __ldcg(zids + c) : -1;""")
wk = rep1(wk, """const int e = idc - ls;
const bool loc = c < T && e >= 0 && e < 32;
const float gg = __shfl_sync(0xffffffffu, gsl, loc ? e : 0);""", """const int e = idc - ls;
const bool loc = c < T && e >= 0 && e < 32;
{ float zs_ = 0.f;
#pragma unroll
for (int i = 0; i < MU; i++) zs_ += zv[i][0].x;
if (lane == 0 && zs_ != 12345.f) TZ(blockIdx.x, 2); }
const float gg = __shfl_sync(0xffffffffu, gsl, loc ? e : 0);""")
wk = rep1(wk, """if (lane == 0) mbar_arrive_cta(smem_u32(&full[i]));
}
return;
}""", """if (lane == 0) mbar_arrive_cta(smem_u32(&full[i]));
}
if (lane == 0) TZ(blockIdx.x, 3);
return;
}""")
wk = rep1(wk, """if (nu > 0) fl_drain<TN>(fl, (u1 - 1) / KC - u0 / KC + 1 - (((cdr & 1) && !zm) ? 1 : 0), out0, out1, T, N0, N1, lane, cm);
return;""", """if (nu > 0) fl_drain<TN>(fl, (u1 - 1) / KC - u0 / KC + 1 - (((cdr & 1) && !zm) ? 1 : 0), out0, out1, T, N0, N1, lane, cm);
if (ZM && lane == 0) { __threadfence(); TZ(blockIdx.x, 6); }
return;""")
wk = rep1(wk, """PDL_WAIT();
const int wg = warp >> 2, wi = warp & 3;
float d[TN / 2];""", """PDL_WAIT();
if (ZM && tid == 0) TZ(blockIdx.x, 4);
const int wg = warp >> 2, wi = warp & 3;
float d[TN / 2];""")
wk = rep1(wk, """if ((cdr & 1) && !zm && u >= u1) fl_last<TN>(d, fl, rb, nf++, tid, wg, wi, lane, out0, out1, T, N0, N1);
else flush(rb);
}
}""", """if ((cdr & 1) && !zm && u >= u1) fl_last<TN>(d, fl, rb, nf++, tid, wg, wi, lane, out0, out1, T, N0, N1);
else flush(rb);
}
if (ZM && tid == 0) TZ(blockIdx.x, 5);
}""")
cu = cu[:w0_] + wk + cu[w1_:]
# --- bnd4z (bnd4_kernel ZM, 4 CTAs): entry, after wait, Y combined, end
cu = rep1(cu, """const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
if (disc & 16) PDL_TRIGGER();
const int rank = cl_rank();""", """const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
if (ZM && tid == 0) TZ(140 + blockIdx.x, 0);
if (disc & 16) PDL_TRIGGER();
const int rank = cl_rank();""")
cu = rep1(cu, """PDL_WAIT(); if (!(disc & 16)) PDL_TRIGGER();
const bool hb = e < nb;""", """PDL_WAIT(); if (!(disc & 16)) PDL_TRIGGER();
if (ZM && tid == 0) TZ(140 + blockIdx.x, 1);
const bool hb = e < nb;""")
cu = rep1(cu, """#pragma unroll
for (int k = 0; k < 8; k++) bv[0][k] *= gv[k];
} else {""", """#pragma unroll
for (int k = 0; k < 8; k++) bv[0][k] *= gv[k];
if (tid == 0) { float q_ = bv[0][0]; if (q_ != 12345.f) TZ(140 + blockIdx.x, 2); }
} else {""")
cu += "\nvoid tz_trace(torch::Tensor out) { cudaMemcpyFromSymbol(out.data_ptr<int64_t>(), g_tz, sizeof(unsigned long long) * 160 * 16);\n" \
      "void* a_ = nullptr; cudaGetSymbolAddress(&a_, g_tz); cudaMemset(a_, 0, sizeof(unsigned long long) * 160 * 16); }\n"
src = L.CUDA_SRC
fns = ["cdr_set", "wgemmc", "wgemm", "ofk", "ofkr", "moeprep", "boundary1", "boundary2", "bnd4", "bnd5", "bnd7", "lts_run",
       "lc_edge", "wgemmz", "bnd4z", "lts_words", "lts_heur", "tz_trace"]
t0c = time.time()
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
mt = load_inline("muse_layer_tailtz_" + str(abs(hash(cu)) % 10**8), cpp_sources=L.CPP_SRC + "\nvoid tz_trace(torch::Tensor out);\n", cuda_sources=cu,
                 functions=fns, extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcublasLt"], verbose=False)
print(f"tail module compiled in {time.time() - t0c:.0f} s", flush=True)
# traced moe8 from the probe source
m8src = L._m8p_src(L.MOE8_SRC)
m8 = load_inline("muse_layer_v384_m8p_tailbase", cpp_sources=L.MOE8_CPP + "\nvoid m8p_stamp(torch::Tensor o, int64_t i);\n", cuda_sources=m8src,
                 functions=["moe8_run", "moe8c_run", "moe8_trace", "m8p_stamp"],
                 extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DM8_FIXED", "-DM8_PWC", "-DM8_TRACE", "-DM8_TRK=99"], verbose=False)
L._ext = mt
L._moe8_mod = lambda *a, **k: m8
G = torch.cuda.get_device_properties(dev).multi_processor_count
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
tr = torch.zeros(264 * 80, dtype=torch.int64)
tz = torch.zeros(160 * 16, dtype=torch.int64)
sb = torch.zeros(8, dtype=torch.int64, device=dev)
UN = {0: "unp entry", 1: "unp w8 after wait", 2: "unp w8 z loaded", 3: "unp w8 B tiles done", 4: "unp cons after wait",
      5: "unp cons last flush", 6: "unp w9 drained+fence"}
BN = {0: "bnd4z entry", 1: "bnd4z after wait", 2: "bnd4z Y combined"}
for sh in shapes:
    data = L._m8p_data(sh, dev)
    ids = L.kernel_fn(data, st)[2]; torch.cuda.synchronize()
    ls = 32 * int(torch.bincount((ids.long() // 32).flatten(), minlength=8).argmax().item())
    data["local_start"].fill_(ls)
    s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_):
        for _ in range(2):
            L.kernel_fn(data, st)
    torch.cuda.current_stream().wait_stream(s_); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        m8.m8p_stamp(sb, 0)
        L.kernel_fn(data, st)
        m8.m8p_stamp(sb, 1)
    torch.cuda.synchronize()
    m8.moe8_trace(tr); mt.tz_trace(tz)
    acc = {}
    def put(k, vals):
        if len(vals) == 0:
            return
        a = acc.setdefault(k, ([], [], []))
        a[0].append(vals.min().item()); a[1].append(vals.median().item()); a[2].append(vals.max().item())
    for r in range(REPS):
        flush.sum(); torch.cuda.synchronize()
        g.replay(); torch.cuda.synchronize()
        m8.moe8_trace(tr); mt.tz_trace(tz)
        v = tr[:264 * 64].view(264, 64).double()
        z = tz.view(160, 16).double()
        ex = v[:G, 60]; ex = ex[ex > 0]
        if len(ex) == 0:
            continue
        t0 = ex.max()
        put("moe8 exit", (ex - t0) / 1000.0)
        for s_i, nm in UN.items():
            col = z[:132, s_i]; col = col[col > 0]
            put(nm, (col - t0) / 1000.0)
        for s_i, nm in BN.items():
            col = z[140:144, s_i]; col = col[col > 0]
            put(nm, (col - t0) / 1000.0)
        put("layer end stamp", (sb.cpu().double()[1:2] - t0) / 1000.0)
    print(f"TAIL {sh}: us after the LAST moe8 CTA exit (min / med / max over CTAs, median over {REPS} replays)", flush=True)
    for k in ["moe8 exit"] + list(UN.values()) + list(BN.values()) + ["layer end stamp"]:
        if k in acc:
            a = acc[k]
            print(f"TAIL {sh}   {k:22s} min {statistics.median(a[0]):7.2f}  med {statistics.median(a[1]):7.2f}  max {statistics.median(a[2]):7.2f}", flush=True)
    del g, data
    torch.cuda.empty_cache()
