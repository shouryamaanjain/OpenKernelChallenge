"""Local in-layer moe8 phase stamps (the m8il probe as a local tool): python m8il_local.py layer.py [shapes] [nvcc flags]
shapes: comma list of d1s,d1f,v1s,v1f (default d1s,v1s). The layer's own MOE8_SRC is compiled with -DM8_TRACE (+ the
extra flags) and swapped into the layer; whole-layer graph replays with a 256 MB flush before each (judge-style inputs:
the residual-stream basis, local_start = the busiest range). Prints per-slot median / max over CTAs (us after the first
moe8 CTA entry), median over REPS (default 16) replays, plus the replay event time. Holds /work/.gpu.lock throughout."""
import os, sys, math, statistics, importlib.util, fcntl, time
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import reference as ref
from torch.utils.cpp_extension import load_inline

LAY = sys.argv[1]
shapes = (sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("-") else "d1s,v1s").split(",")
extra = [a for a in sys.argv[2:] if a.startswith("-")]
REPS = int(os.environ.get("REPS", "16"))
dev = "cuda"
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev, router_seed=7566792160692502263)
spec = importlib.util.spec_from_file_location("m8lay", LAY)
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
st = L.prepare(w)
def _m8rt_patch(src):
    def r(o, n):
        assert src.count(o) == 1, (src.count(o), o[:80])
        return src.replace(o, n)
    src = r("#define M8T(slot) do { if ((threadIdx.x & 255) == 0 && (slot) < 64) g_m8tr[blockIdx.x * 64 + (slot)] = gtime(); } while (0)",
            "#define M8T(slot) do { if ((threadIdx.x & 255) == 0 && (slot) < 64) g_m8tr[blockIdx.x * 64 + (slot)] = gtime(); } while (0)\n#define M8RT(slot) do { if ((threadIdx.x & 31) == 0) g_m8tr[blockIdx.x * 64 + (slot)] = gtime(); } while (0)")
    src = r("#define M8T(slot) do {} while (0)", "#define M8T(slot) do {} while (0)\n#define M8RT(slot) do {} while (0)")
    src = r("""} else {
asm volatile("griddepcontrol.wait;" ::: "memory");
if (p.ltrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
}
if (p.froute) {""", """} else {
asm volatile("griddepcontrol.wait;" ::: "memory");
if (p.ltrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
if (!rdry) M8RT(40);
}
if (p.froute) {""")
    src = r("""k7 = (f2ord(sc[7] + frbi[7]) & 0xFFFFFF00u) | (uint32_t)(255 - (7 * 32 + lane));
if (p.fastr) {""", """k7 = (f2ord(sc[7] + frbi[7]) & 0xFFFFFF00u) | (uint32_t)(255 - (7 * 32 + lane));
if (!rdry && k0 == 0xFFFFFFFFu) k7 = 0;
if (!rdry) M8RT(41);
if (p.fastr) {""")
    src = r("""MP_CAS(k0, k1) MP_CAS(k2, k3) MP_CAS(k4, k5) MP_CAS(k6, k7)
}
}
uint32_t mine = k0;""", """MP_CAS(k0, k1) MP_CAS(k2, k3) MP_CAS(k4, k5) MP_CAS(k6, k7)
}
}
if (!rdry) M8RT(42);
uint32_t mine = k0;""")
    src = r("""__syncwarp();
if (lane == 0 && !rdry) mbar_arrive_rel(bars_s + TABB * 8);""", """if (!rdry) M8RT(43);
__syncwarp();
if (lane == 0 && !rdry) mbar_arrive_rel(bars_s + TABB * 8);
if (!rdry) M8RT(44);""")
    return src
L.MOE8_SRC = _m8rt_patch(L.MOE8_SRC)
if "void moe8_trace(torch::Tensor out) {\n}" in L.MOE8_SRC:   # release files: unif emptied the body
    L.MOE8_SRC = L.MOE8_SRC.replace("void moe8_trace(torch::Tensor out) {\n}",
        "void moe8_trace(torch::Tensor out) {\ncudaMemcpyFromSymbol(out.data_ptr<int64_t>(), m8::g_m8tr, sizeof(unsigned long long) * 264 * 64);\n}")
tag = "m8illoc_" + "".join(ch for ch in "".join(extra) if ch.isalnum())[:40] + "_" + str(abs(hash(L.MOE8_SRC)) % 10**8)
t0c = time.time()
m = load_inline(tag, cpp_sources=L.MOE8_CPP, cuda_sources=L.MOE8_SRC, functions=["moe8_run", "moe8c_run", "moe8_trace"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DM8_TRACE", "-DM8_TRK=99"] + extra,
                verbose=False)
print(f"compiled {tag} in {time.time() - t0c:.0f} s {extra}", flush=True)
L._moe8_mod = lambda *a, **k: m
L._m8_fixed_ok = lambda: False
G = torch.cuda.get_device_properties(dev).multi_processor_count
tr = torch.zeros(264 * 64, dtype=torch.int64)
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
names = {40: "R: after PDL wait", 41: "R: logits+keys", 42: "R: sort done", 43: "R: tables built", 44: "R: TABB arrived", 56: "R: FRB (p) landed", 57: "R: XLB", 0: "entry", 1: "after PDL wait", 2: "tables ready", 53: "cluster arrive", 51: "C: B loads issued",
         54: "P: after bar 6", 55: "P: policies", 50: "C: dry end", 32: "W2(0) end", 49: "P: first TMA issued", 52: "C: after cluster wait",
         48: "C: first stage data", 59: "C: loop end", 60: "exit (cluster_sync)", 61: "moe8c entry", 62: "moe8c after wait",
         63: "moe8c end"}
for k in range(12):
    names[3 + 2 * k] = f"W13({k}) end"
order = [0, 1, 40, 41, 42, 43, 44, 2, 56, 57, 53, 51, 54, 55, 50, 49, 52, 48, 32] + [3 + 2 * k for k in range(12)] + [59, 60, 61, 62, 63]
gen = torch.Generator(device=dev).manual_seed(4321)
_gb = torch.Generator().manual_seed(5354)
mean = torch.randn((8192,), generator=_gb).to(dev)
shared = torch.randn((4, 8192), generator=_gb).to(dev)
cfgs = {"d1s": (1, 1, "sliding"), "d1f": (1, 1, "full"), "v1s": (1, 8, "sliding"), "v1f": (1, 8, "full")}
for sh in shapes:
    Bt, Lq, layer = cfgs[sh]
    T, ctx = Bt * Lq, 80000
    window = 2048 if layer == "sliding" else 0
    seq = torch.full((Bt,), ctx, dtype=torch.int64, device=dev)
    max_pages = ctx + Lq
    total = Bt * max_pages
    perm = torch.randperm(total, generator=gen, device=dev).to(torch.int32)
    page_table = torch.full((Bt, max_pages), -1, dtype=torch.int32, device=dev)
    page_table[0, :ctx + Lq] = perm[:ctx + Lq]
    positions = (seq[:, None] + torch.arange(Lq, device=dev)).reshape(-1)
    cache_loc = torch.gather(page_table.long(), 1, positions.view(Bt, Lq)).reshape(-1)
    uu = torch.randn((2, 64), generator=gen, device=dev)
    uu = uu * torch.rsqrt(uu.pow(2).mean(-1, keepdim=True))
    lo, hi = (0.3, 0.75) if layer == "sliding" else (0.5, 0.62)
    c2 = lo + (hi - lo) * torch.rand((2, 1), generator=gen, device=dev)
    x = torch.randn((total, 2, 64), generator=gen, device=dev)
    kc = (c2.sqrt() * uu + (1 - c2).sqrt() * x).to(torch.float8_e4m3fn).view(total, 1, 2, 64)
    vc = torch.randn((total, 2, 64), generator=gen, device=dev).to(torch.float8_e4m3fn).view(total, 1, 2, 64)
    del x
    coef = torch.randn((T, 4), generator=gen, device=dev)
    scl = torch.ones((Bt, Lq, 1), device=dev)
    if 1 < Lq <= 8:
        scl[:, 1:] = 0.6
    scl = scl.reshape(T, 1)
    stream = (scl * (0.7 * mean + math.sqrt(0.9 / 4) * coef @ shared)
              + (1 - 0.9 * scl * scl).sqrt() * torch.randn((T, 8192), generator=gen, device=dev))
    attn_input = (stream * torch.rsqrt(stream.pow(2).mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    data = {"stream": stream, "attn_input": attn_input, "positions": positions, "cache_loc": cache_loc,
            "cache_seqlens": (seq + Lq).to(torch.int32), "cu_seqlens_q": torch.arange(0, T + 1, Lq, dtype=torch.int32, device=dev),
            "scheduler_metadata": None, "k_cache": kc, "v_cache": vc,
            "k_scale": torch.tensor(1.0, device=dev), "v_scale": torch.tensor(1.0, device=dev),
            "page_table": page_table, "seq_lens": seq.to(torch.int32),
            "local_start": torch.tensor([0], dtype=torch.int32, device=dev),
            "config": {"batch": Bt, "q_len": Lq, "tokens": T, "hidden": 8192, "num_q_heads": 16, "num_kv_heads": 2,
                       "head_dim": 64, "page_size": 1, "window": window, "rope_theta": 500000.0 if window else 0.0,
                       "qk_scale_factor": 5.4730064863875, "sm_scale": 0.125, "kv_scale": 1.0, "n_experts": 256,
                       "top_k": 8, "local_experts": 32}}
    ids = L.kernel_fn(data, st)[2]
    torch.cuda.synchronize()
    pairs = torch.bincount((ids.long() // 32).flatten(), minlength=8)
    ls = 32 * int(pairs.argmax().item())
    data["local_start"].fill_(ls)
    ids = L.kernel_fn(data, st)[2]
    torch.cuda.synchronize()
    loc = ids[(ids >= ls) & (ids < ls + 32)].long() - ls
    cnt = sorted([c for c in torch.bincount(loc, minlength=32).tolist() if c], reverse=True)
    s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_):
        for _ in range(2):
            L.kernel_fn(data, st)
    torch.cuda.current_stream().wait_stream(s_); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        L.kernel_fn(data, st)
    torch.cuda.synchronize()
    acc = {sl: ([], []) for sl in order}
    evs = []
    for r in range(REPS):
        if os.environ.get("WARM"):
            g.replay()   # code + small data warm in L2 (no flush)
        else:
            flush.sum()
        torch.cuda.synchronize()
        a_, b_ = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a_.record(); g.replay(); b_.record(); torch.cuda.synchronize()
        evs.append(a_.elapsed_time(b_) * 1e3)
        m.moe8_trace(tr)
        v = tr.view(264, 64).double()
        e0 = v[:G, 0]
        t0 = e0[e0 > 0].min()
        for sl in order:
            col = v[:T, sl] if sl >= 61 else v[:G, sl]
            col = col[col > 0]
            if len(col) == 0:
                continue
            d = (col - t0) / 1000.0
            acc[sl][0].append(d.median().item()); acc[sl][1].append(d.max().item())
    print(f"M8L {sh}: routes {sum(cnt)} / {len(cnt)} experts {cnt}; event med {statistics.median(evs):.2f} "
          f"min {min(evs):.2f} us", flush=True)
    for sl in order:
        md, mx = acc[sl]
        if len(md) == 0:
            continue
        print(f"M8L {sh}   {names[sl]:22s} med {statistics.median(md):6.2f}  max {statistics.median(mx):6.2f}", flush=True)
    del g, data, kc, vc
    torch.cuda.empty_cache()
