"""Local per-stage moe8 timing (clock64, warp 0 of every CTA + producer + reducer) at d1, whole-layer graph replays with
a 256 MB flush. usage (container): python3 m8stage_local.py /work/muse_bf16_proj/scratch/m8probe/sub_m8p.py [d1s] [extra nvcc flags]
Prints per stage n (0..11 = W13(0) 0-3, W13(1) 4-7, W2(0) 8-9, W2(1) 10-11) the median over 2-unit CTAs and replays of:
issue (producer TMA issued), wait start, data (full barrier passed), released (empty arrive), red end (W2 only), in us
after the CTA's own first issue."""
import os, sys, statistics, importlib.util, fcntl, time
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import reference as ref
from torch.utils.cpp_extension import load_inline

LAY = sys.argv[1]
shapes = (sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("-") else "d1s").split(",")
extra = [a for a in sys.argv[2:] if a.startswith("-")]
VARIANT = os.environ.get("M8V", "")
REPS = int(os.environ.get("REPS", "24"))
dev = "cuda"
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev, router_seed=7566792160692502263)
os.environ["MUSE_M8P"] = "0"
spec = importlib.util.spec_from_file_location("m8stlay", LAY)
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
st = L.prepare(w)


def r(src, o, n):
    assert src.count(o) == 1, (src.count(o), o[:90])
    return src.replace(o, n)


src = L._m8p_src(L.MOE8_SRC)
_p0 = src.index("if (pw) {\nconstexpr int DRYU = 0;")
_p1 = src.index('return;\n}\n#endif\nasm volatile("griddepcontrol.wait;" ::: "memory");\nM8T(1);', _p0)
_pre, _pw, _post = src[:_p0], src[_p0:_p1], src[_p1:]
_pre = r(_pre, "__device__ long long g_m8tc[264 * 16];",
        "__device__ long long g_m8tc[264 * 16];\n__device__ long long g_m8tf[264 * 64];\n__device__ long long g_m8tw[264 * 64];\n"
        "#define TF(slot) do { if (_tfs) _tfs[(slot)] = clock64(); else g_m8tf[blockIdx.x * 64 + (slot)] = clock64(); } while (0)")
_pre = r(_pre, "#define M8RC(slot) do {} while (0)", "#define M8RC(slot) do {} while (0)\n#define TF(slot) do {} while (0)")
if os.environ.get("NOM8T"):
    _pre = r(_pre, "#define M8T(slot) do { if ((threadIdx.x & 255) == 0 && (slot) < 64) g_m8tr[blockIdx.x * 64 + (slot)] = gtime(); } while (0)",
             "#define M8T(slot) do { if ((threadIdx.x & 255) == 0 && ((slot) == 0 || (slot) == 60)) g_m8tr[blockIdx.x * 64 + (slot)] = gtime(); } while (0)")
# W13 consumer stages
_pw = r(_pw, """const int slot = n % NSLOT;
if (!dry) mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
if (k == 0 && i == 0) M8T(48);""", """const int slot = n % NSLOT;
if (!dry && threadIdx.x == 0 && n < 12) TF(3 * n);
if (!dry) mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
if (!dry && threadIdx.x == 0 && n < 12) TF(3 * n + 1);
if (k == 0 && i == 0) M8T(48);""")
_pw = r(_pw, """pk[(i * NCW + warp) * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
__syncwarp();
if (lane == 0) mbar_arrive(bars_s + (NSLOT + slot) * 8);
}""", """pk[(i * NCW + warp) * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
__syncwarp();
if (lane == 0) mbar_arrive(bars_s + (NSLOT + slot) * 8);
if (threadIdx.x == 0 && n < 12) TF(3 * n + 2);
}""")
# XCH wait
_pw = r(_pw, """if (!dry) mbar_wait_cl(bars_s + (XCH + j) * 8, (kk / NXB) & 1);
if (!dry) M8T(4 + 2 * kk);""", """if (!dry && threadIdx.x == 0 && kk < 2) TF(36 + 2 * kk);
if (!dry) mbar_wait_cl(bars_s + (XCH + j) * 8, (kk / NXB) & 1);
if (!dry && threadIdx.x == 0 && kk < 2) TF(37 + 2 * kk);
if (!dry) M8T(4 + 2 * kk);""")
# W2 consumer stages
_pw = r(_pw, """const int slot = n % NSLOT;
if (!dry) mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
#pragma unroll
for (int hb = 0; hb < NBAT; hb++) {""", """const int slot = n % NSLOT;
if (!dry && threadIdx.x == 0 && n < 12) TF(3 * n);
if (!dry) mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
if (!dry && threadIdx.x == 0 && n < 12) TF(3 * n + 1);
#pragma unroll
for (int hb = 0; hb < NBAT; hb++) {""")
_pw = r(_pw, """if (hb == NBAT - 1 && lane == 0 && !dry) mbar_arrive(bars_s + (NSLOT + slot) * 8);""",
        """if (hb == NBAT - 1 && lane == 0 && !dry) mbar_arrive(bars_s + (NSLOT + slot) * 8);
if (hb == NBAT - 1 && !dry && threadIdx.x == 0 && n < 12) TF(3 * n + 2);""")
_pw = r(_pw, """if (!dry) red_add_v4(zt[i] + rb, v);
}
}
}
}""", """if (!dry) red_add_v4(zt[i] + rb, v);
}
}
if (!dry && threadIdx.x == 0 && n >= 8 && n < 12) TF(40 + n - 8);
}
}""")
# producer issue times, reducer inter sent, entry / exit
_pw = r(_pw, "if (n == 0) { M8T(49); M8RC(6); }", "if (n == 0) { M8T(49); M8RC(6); }\nif (n < 12) TF(44 + n);")
_pw = r(_pw, "if (!dry && k < 3) M8RT(27 + k);", "if (!dry && k < 3) M8RT(27 + k);\nif (!dry && k < 2 && lane == 0) TF(58 + k);")
_pre = r(_pre, "if (threadIdx.x == 0) { M8RC(7); }", "if (threadIdx.x == 0) { M8RC(7); TF(56); }")
_pre = r(_pre, "const uint32_t rank = cluster_rank(), other = rank ^ 1u;",
         "const uint32_t rank = cluster_rank(), other = rank ^ 1u;\n#ifdef M8_TRACE\n__shared__ long long _tfs_arr[64];\n__shared__ long long _tfw[64];\nlong long* _tfs = SMSTAMP ? _tfs_arr : nullptr;\nif (SMSTAMP && threadIdx.x < 64) { _tfs_arr[threadIdx.x] = 0; _tfw[threadIdx.x] = 0; }\n__syncthreads();\n#endif")
_pw = r(_pw, "if (threadIdx.x == 0) { M8RC(8); }", "if (threadIdx.x == 0) { M8RC(8); TF(57); if (_tfs) { for (int q_ = 0; q_ < 64; q_++) { g_m8tf[blockIdx.x * 64 + q_] = _tfs[q_]; g_m8tw[blockIdx.x * 64 + q_] = _tfw[q_]; } } }")
src = _pre + _pw + _post
src = r(src, "cudaMemcpyFromSymbol(out.data_ptr<int64_t>() + 264 * 64, m8::g_m8tc, sizeof(long long) * 264 * 16);",
        "cudaMemcpyFromSymbol(out.data_ptr<int64_t>() + 264 * 64, m8::g_m8tc, sizeof(long long) * 264 * 16);\n"
        "cudaMemcpyFromSymbol(out.data_ptr<int64_t>() + 264 * 80, m8::g_m8tf, sizeof(long long) * 264 * 64);\n"
        "{ void* b_ = nullptr; cudaGetSymbolAddress(&b_, m8::g_m8tf); cudaMemset(b_, 0, sizeof(long long) * 264 * 64); }\n"
        "cudaMemcpyFromSymbol(out.data_ptr<int64_t>() + 264 * 144, m8::g_m8tw, sizeof(long long) * 264 * 64);\n"
        "{ void* b2_ = nullptr; cudaGetSymbolAddress(&b2_, m8::g_m8tw); cudaMemset(b2_, 0, sizeof(long long) * 264 * 64); }")
if VARIANT:
    exec(open(VARIANT).read())   # defines patch(src) -> src for an experimental variant
    src = patch(src)
tag = "m8st_" + str(abs(hash(src + "".join(extra))) % 10**8)
t0c = time.time()
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
m8 = load_inline(tag, cpp_sources=L.MOE8_CPP + "\nvoid m8p_stamp(torch::Tensor o, int64_t i);\n", cuda_sources=src,
                 functions=["moe8_run", "moe8c_run", "moe8_trace", "m8p_stamp"],
                 extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DM8_FIXED", "-DM8_PWC", "-DM8_TRACE", "-DM8_TRK=99", "-DSMSTAMP=" + os.environ.get("SMSTAMP", "1")] + extra,
                 verbose=False)
print(f"compiled {tag} in {time.time() - t0c:.0f} s {extra} {VARIANT}", flush=True)
L._moe8_mod = lambda *a, **k: m8
G = torch.cuda.get_device_properties(dev).multi_processor_count
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
tr = torch.zeros(264 * 208, dtype=torch.int64)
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
        L.kernel_fn(data, st)
    torch.cuda.synchronize()
    m8.moe8_trace(tr)
    acc = {}
    evs = []
    for rep in range(REPS):
        flush.sum(); torch.cuda.synchronize()
        a_, b_ = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a_.record(); g.replay(); b_.record(); torch.cuda.synchronize()
        evs.append(a_.elapsed_time(b_) * 1e3)
        m8.moe8_trace(tr)
        gt = tr[:264 * 64].view(264, 64).double()
        tf = tr[264 * 80:264 * 144].view(264, 64).double()
        for b in range(G):
            if tf[b, 56] <= 0 or tf[b, 57] <= 0 or gt[b, 0] <= 0 or gt[b, 60] <= 0:
                continue
            if tf[b, 3 * 11 + 2] <= 0:   # only CTAs with 2 units (12 stages)
                continue
            cpu = (tf[b, 57] - tf[b, 56]) / (gt[b, 60] - gt[b, 0]) * 1000.0   # cycles per us
            t0 = tf[b, 44] if tf[b, 44] > 0 else tf[b, 56]
            def put(k, x):
                acc.setdefault(k, []).append(((x - t0) / cpu).item())
            for n in range(12):
                for j, nm in enumerate(("wait", "data", "rel")):
                    if tf[b, 3 * n + j] > 0:
                        put((n, nm), tf[b, 3 * n + j])
                if tf[b, 44 + n] > 0:
                    put((n, "issue"), tf[b, 44 + n])
                if n >= 8 and tf[b, 40 + n - 8] > 0:
                    put((n, "red"), tf[b, 40 + n - 8])
            for kk in range(2):
                if tf[b, 36 + 2 * kk] > 0:
                    put(("xch%d" % kk, "start"), tf[b, 36 + 2 * kk]); put(("xch%d" % kk, "end"), tf[b, 37 + 2 * kk])
            for k in range(2):
                if tf[b, 58 + k] > 0:
                    put(("inter%d" % k, "sent"), tf[b, 58 + k])
            put(("exit", "t"), tf[b, 57])
            tw = tr[264 * 144:264 * 208].view(264, 64).double()
            for w_ in range(16):
                if tw[b, 3 * w_] > 0 and tw[b, 3 * w_ + 1] > 0:
                    put(("w%02d" % w_, "rel3"), tw[b, 3 * w_]); put(("w%02d" % w_, "wait4"), tw[b, 3 * w_ + 1]); put(("w%02d" % w_, "data4"), tw[b, 3 * w_ + 2])
            if tw[b, 50] > 0 and tw[b, 51] > 0:
                acc.setdefault(("cal", "d"), []).append(((tw[b, 51] - tw[b, 50]) / cpu).item())
                acc.setdefault(("cal", "d0"), []).append(((tw[b, 50] - tw[b, 0]) / cpu).item())
            if tw[b, 48] > 0:
                put(("red", "pkb"), tw[b, 48]); put(("red", "sum"), tw[b, 49])
            for q_, nm in ((60, "pre-sync"), (61, "post-sync"), (62, "post-arrive"), (63, "post-getu")):
                if tf[b, q_] > 0:
                    put(("tr", nm), tf[b, q_])
    md = lambda k: statistics.median(acc[k]) if k in acc else float("nan")
    print(f"M8ST {sh}: event med {statistics.median(evs):.2f} us; per stage (us after the CTA's first TMA issue; median over 2-unit CTAs x {REPS})", flush=True)
    print("M8ST  n  phase     issue    wait    data     rel     red   wait-dur  proc  data-issue", flush=True)
    for n in range(12):
        ph = "W13(0)" if n < 4 else "W13(1)" if n < 8 else "W2(0)" if n < 10 else "W2(1)"
        wd = md((n, "data")) - md((n, "wait"))
        pr = md((n, "rel")) - md((n, "data"))
        print(f"M8ST {n:2d}  {ph:7s} {md((n, 'issue')):7.2f} {md((n, 'wait')):7.2f} {md((n, 'data')):7.2f} {md((n, 'rel')):7.2f} "
              f"{md((n, 'red')):7.2f}  {wd:7.2f} {pr:6.2f} {md((n, 'data')) - md((n, 'issue')):7.2f}", flush=True)
    for kk in range(2):
        print(f"M8ST xch{kk}: start {md(('xch%d' % kk, 'start')):.2f} end {md(('xch%d' % kk, 'end')):.2f}; reducer inter{kk} sent {md(('inter%d' % kk, 'sent')):.2f}", flush=True)
    print(f"M8ST exit {md(('exit', 't')):.2f}", flush=True)
    print(f"M8WP stamp calibration: back-to-back clock64 stamps {md(('cal', 'd')) * 1000:.0f} ns; stamp after rel3 {md(('cal', 'd0')) * 1000:.0f} ns", flush=True)
    print(f"M8WP reducer k=0: PKB passed {md(('red', 'pkb')):.2f}  partial sums done {md(('red', 'sum')):.2f}", flush=True)
    for w_ in range(16):
        k_ = "w%02d" % w_
        print(f"M8WP warp {w_:2d} (SMSP {w_ % 4}): unit0 last rel {md((k_, 'rel3')):.2f}  unit1 wait {md((k_, 'wait4')):.2f}  data {md((k_, 'data4')):.2f}  gap {md((k_, 'wait4')) - md((k_, 'rel3')):.2f}", flush=True)
    print("M8ST transition k=0: " + "  ".join(f"{nm} {md(('tr', nm)):.2f}" for nm in ("pre-sync", "post-sync", "post-arrive", "post-getu")), flush=True)
    del g, data
    torch.cuda.empty_cache()
