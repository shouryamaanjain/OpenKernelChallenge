#!/usr/bin/env python3
"""Build the H200 moe8 stamp probe (decode-layer CHECK submission) from a layer file.

usage: mk_m8probe.py BASE OUT
- PX off (_PX default 0) and PX_SRC blanked for room (T = 128 qkv / o fall back to cuBLASLt; the probe only reports d1).
- prepare() starts two traced moe8 builds in background threads (the production -DM8_FIXED -DM8_PWC flags + -DM8_TRACE
  -DM8_TRK=99; variant VA = logits loads issued before the 16 KB p TMA in W_RED) and, at its end, runs whole-layer graph
  replays (256 MB flush before each, judge-like d1 sliding / full inputs, busiest local_start) with the traced module
  swapped in, then restores the production module. A 1-thread globaltimer stamp kernel is captured before and after
  kernel_fn (layer start / end on the moe8 stamps' clock). Everything runs inside try/except: the probe never fails
  prepare, and kernel_fn / the production modules are untouched.
Prints lines starting with 'M8P' (per-slot min / med / max over CTAs, us after the first moe8 CTA's entry, median over
REPS replays; event times of the production and traced graphs; stream rate; tail = layer end stamp - last moe8 exit).
"""
import sys

base, out = sys.argv[1], sys.argv[2]
s = open(base).read()
Q = '"' * 3


def rep1(t, a, b):
    assert t.count(a) == 1, (t.count(a), a[:100])
    return t.replace(a, b)


# 1. PX off + PX_SRC blanked
s = rep1(s, '_PX = int(os.environ.get("MUSE_PX", "3"))', '_PX = int(os.environ.get("MUSE_PX", "0"))')
a = s.index('PX_SRC = r' + Q) + len('PX_SRC = r' + Q)
b = s.index(Q, a)
s = s[:a] + "// PX_SRC dropped: m8 probe (PX off)\n" + s[b:]

# 2. probe code (module level, before prepare)
PROBE = r'''
_M8P_ON = int(os.environ.get("MUSE_M8P", "1"))
_M8P_REPS = int(os.environ.get("MUSE_M8P_REPS", "24"))
_m8p_mods = {}
_m8p_err = []

def _m8p_src(src):
    def r(o, n):
        assert src.count(o) == 1, (src.count(o), o[:80])
        return src.replace(o, n)
    src = r("#define M8T(slot) do { if ((threadIdx.x & 255) == 0 && (slot) < 64) g_m8tr[blockIdx.x * 64 + (slot)] = gtime(); } while (0)",
            "#define M8T(slot) do { if ((threadIdx.x & 255) == 0 && (slot) < 64) g_m8tr[blockIdx.x * 64 + (slot)] = gtime(); } while (0)\n"
            "#define M8RT(slot) do { if ((threadIdx.x & 31) == 0) g_m8tr[blockIdx.x * 64 + (slot)] = gtime(); } while (0)\n"
            "__device__ long long g_m8tc[264 * 16];\n"
            "#define M8RC(slot) do { if ((threadIdx.x & 31) == 0) g_m8tc[blockIdx.x * 16 + (slot)] = clock64(); } while (0)")
    src = r("#define M8T(slot) do {} while (0)", "#define M8T(slot) do {} while (0)\n#define M8RT(slot) do {} while (0)\n#define M8RC(slot) do {} while (0)")
    src = r("M8T(0);\nif (!p.ltrig)", "M8T(0);\nif (threadIdx.x == 0) { M8RC(7); }\nif (!p.ltrig)")
    src = r("__syncwarp();\ncluster_sync();\nM8T(60);\nreturn;\n}\n#endif", "__syncwarp();\ncluster_sync();\nM8T(60);\nif (threadIdx.x == 0) { M8RC(8); }\nreturn;\n}\n#endif")
    src = r("""} else {
asm volatile("griddepcontrol.wait;" ::: "memory");
if (p.ltrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
}
if (p.froute) {""", """} else {
asm volatile("griddepcontrol.wait;" ::: "memory");
if (p.ltrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
if (!rdry) { M8RT(40); M8RC(0); }
}
if (p.froute) {""")
    src = r("""k7 = (f2ord(sc[7] + frbi[7]) & 0xFFFFFF00u) | (uint32_t)(255 - (7 * 32 + lane));
if (p.fastr) {""", """k7 = (f2ord(sc[7] + frbi[7]) & 0xFFFFFF00u) | (uint32_t)(255 - (7 * 32 + lane));
if (!rdry) { M8RC(1); }
if (p.fastr) {""")
    src = r("""MP_CAS(k0, k1) MP_CAS(k2, k3) MP_CAS(k4, k5) MP_CAS(k6, k7)
}
}
uint32_t mine = k0;""", """MP_CAS(k0, k1) MP_CAS(k2, k3) MP_CAS(k4, k5) MP_CAS(k6, k7)
}
}
if (!rdry) { M8RC(2); }
uint32_t mine = k0;""")
    src = r("""__syncwarp();
if (lane == 0 && !rdry) mbar_arrive_rel(bars_s + TABB * 8);""", """if (!rdry) { M8RC(3); }
#ifdef M8P_RTMA
if (lane == 0 && !rdry) {
const int ui0 = S.ul[0];
if (ui0 != UL_END && ui0 != UL_PEND) {
const int e0 = ui0 & 255, q0 = (ui0 >> 8) & 255;
const uint64_t pol0 = (ui0 >> 24) ? l2_evict_first() : l2_evict_normal();
const uint8_t* b130 = p.w1 + L2W(((size_t)e0 * 512 + 8 * q0 + 4 * rank) * STAGE);
for (int i = 0; i < NSLOT; i++) {
mbar_expect_tx(bars_s + i * 8, STAGE);
tma_load_ef(ring_s + i * STAGE, b130 + (size_t)i * STAGE, STAGE, bars_s + i * 8, pol0);
}
M8RT(49); M8RC(6);
}
}
#endif
__syncwarp();
if (lane == 0 && !rdry) mbar_arrive_rel(bars_s + TABB * 8);
if (!rdry) { M8RC(4); }""")
    src = r("if (lane == 0 && !dry) { mbar_arrive(bars_s + (PKF + b) * 8); mbar_expect_tx(bars_s + (XCH + j) * 8, MAXT * 32 * 2); }",
            "if (lane == 0 && !dry) { mbar_arrive(bars_s + (PKF + b) * 8); mbar_expect_tx(bars_s + (XCH + j) * 8, MAXT * 32 * 2); }\nif (!dry && k < 3) M8RT(27 + k);")
    src = r("if (n == 0) M8T(49);\n}\nn++;\n};", "if (n == 0) { M8T(49); M8RC(6); }\n}\nn++;\n};")
    src = r("M8T(54);\n}\nconst int ui = dry ? DRYU : getu(k);", "M8RC(5);\n}\nconst int ui = dry ? DRYU : getu(k);")
    src = r("""for (int i = 0; i < 4; i++) {
issue(b13 + (size_t)i * STAGE, dry);""", """for (int i = 0; i < 4; i++) {
#ifdef M8P_RTMA
if (!dry && k == 0 && i < NSLOT) { n++; continue; }
#endif
issue(b13 + (size_t)i * STAGE, dry);""")
    src = r("""mbar_wait(bars_s + FRB * 8, 0);
#pragma unroll 8""", """mbar_wait(bars_s + FRB * 8, 0);
M8RT(56);
#pragma unroll 8""")
    src = r("if (lane == 0) mbar_arrive_rel(bars_s + XLB * 8);", "if (lane == 0) mbar_arrive_rel(bars_s + XLB * 8);\nM8RT(57);")
    src = r("void moe8_trace(torch::Tensor out) {\n}",
            "void moe8_trace(torch::Tensor out) {\ncudaMemcpyFromSymbol(out.data_ptr<int64_t>(), m8::g_m8tr, sizeof(unsigned long long) * 264 * 64);\n"
            "cudaMemcpyFromSymbol(out.data_ptr<int64_t>() + 264 * 64, m8::g_m8tc, sizeof(long long) * 264 * 16);\n"
            "void* a_ = nullptr; cudaGetSymbolAddress(&a_, m8::g_m8tr); cudaMemset(a_, 0, sizeof(unsigned long long) * 264 * 64);\n"
            "cudaGetSymbolAddress(&a_, m8::g_m8tc); cudaMemset(a_, 0, sizeof(long long) * 264 * 16);\n}")
    src += """
__global__ void m8p_stamp_k(unsigned long long* o, int i) { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); o[i] = t; }
void m8p_stamp(torch::Tensor o, int64_t i) {
m8p_stamp_k<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(reinterpret_cast<unsigned long long*>(o.data_ptr<int64_t>()), (int)i);
}
"""
    return src

def _m8p_build(tag, vb):
    try:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        _m8p_mods[tag] = load_inline("muse_layer_v384_m8p_" + tag, cpp_sources=MOE8_CPP + "\nvoid m8p_stamp(torch::Tensor o, int64_t i);\n",
                                     cuda_sources=_m8p_src(MOE8_SRC), functions=["moe8_run", "moe8c_run", "moe8_trace", "m8p_stamp"],
                                     extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DM8_FIXED", "-DM8_PWC", "-DM8_TRACE", "-DM8_TRK=99"] + (["-DM8P_RTMA"] if vb else []),
                                     verbose=False)
    except BaseException as e:
        _m8p_err.append(f"{tag}: {type(e).__name__}: {str(e)[:300]}")

def _m8p_start():
    if not _M8P_ON:
        return []
    import threading as _thp
    ths = [_thp.Thread(target=_m8p_build, args=("base", False))]
    for t in ths:
        t.start()
    return ths

def _m8p_data(sh, dev):
    import math as _ma
    gen = torch.Generator(device=dev).manual_seed(4321 + (0 if sh == "d1s" else 17))
    gb = torch.Generator().manual_seed(5354)
    mean = torch.randn((8192,), generator=gb).to(dev)
    shared = torch.randn((4, 8192), generator=gb).to(dev)
    layer = "sliding" if sh == "d1s" else "full"
    Bt, Lq, T, ctx = 1, 1, 1, 80000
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
    stream = (0.7 * mean + _ma.sqrt(0.9 / 4) * coef @ shared) + _ma.sqrt(0.1) * torch.randn((T, 8192), generator=gen, device=dev)
    attn_input = (stream * torch.rsqrt(stream.pow(2).mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    return {"stream": stream, "attn_input": attn_input, "positions": positions, "cache_loc": cache_loc,
            "cache_seqlens": (seq + Lq).to(torch.int32), "cu_seqlens_q": torch.arange(0, T + 1, Lq, dtype=torch.int32, device=dev),
            "scheduler_metadata": None, "k_cache": kc, "v_cache": vc,
            "k_scale": torch.tensor(1.0, device=dev), "v_scale": torch.tensor(1.0, device=dev),
            "page_table": page_table, "seq_lens": seq.to(torch.int32),
            "local_start": torch.tensor([0], dtype=torch.int32, device=dev),
            "config": {"batch": Bt, "q_len": Lq, "tokens": T, "hidden": 8192, "num_q_heads": 16, "num_kv_heads": 2,
                       "head_dim": 64, "page_size": 1, "window": window, "rope_theta": 500000.0 if window else 0.0,
                       "qk_scale_factor": 5.4730064863875, "sm_scale": 0.125, "kv_scale": 1.0, "n_experts": 256,
                       "top_k": 8, "local_experts": 32}}

_M8P_NAMES = {0: "entry", 40: "R after PDL wait", 41: "R logits+keys", 42: "R sort done", 43: "R tables built", 44: "R TABB arrived",
              56: "R FRB (p) landed", 57: "R XLB (rr)", 54: "P after TABB", 49: "P first TMA", 51: "C B built", 52: "C after cl wait",
              48: "C data0", 3: "W13(0) end", 4: "inter(0) ready", 5: "W13(1) end", 6: "inter(1) ready", 7: "W13(2) end",
              8: "inter(2) ready", 32: "W2(0) end", 33: "W2(1) end", 34: "W2(2) end", 59: "C loop end", 60: "exit", 50: "C dry end", 27: "R inter(0) sent", 28: "R inter(1) sent", 29: "R inter(2) sent"}
_M8P_ORDER = [0, 40, 41, 42, 43, 44, 56, 57, 54, 49, 50, 51, 52, 48, 3, 27, 4, 5, 28, 6, 7, 29, 8, 32, 33, 34, 59, 60]
_M8P_RCN = {1: "logits+keys", 2: "sort done", 3: "tables built", 4: "TABB arrived", 5: "P after TABB", 6: "first TMA"}

def _m8p_run(st, ths):
    global _moe8_mod
    if not _M8P_ON:
        return
    import statistics as _stx, time as _tm
    t_beg = _tm.time()
    for t in ths:
        t.join()
    print(f"M8P builds joined after {_tm.time() - t_beg:.1f} s: {sorted(_m8p_mods)} errors {_m8p_err}", flush=True)
    if "base" not in _m8p_mods:
        return
    dev = "cuda"
    G = torch.cuda.get_device_properties(dev).multi_processor_count
    orig = _moe8_mod
    flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    tr = torch.zeros(264 * 80, dtype=torch.int64)
    stampb = torch.zeros(8, dtype=torch.int64, device=dev)
    W13B, W2B = 512 * 36864, 64 * 256 * 576
    try:
        for sh in ("d1s", "d1f"):
            data = _m8p_data(sh, dev)
            ids = kernel_fn(data, st)[2]
            torch.cuda.synchronize()
            pairs = torch.bincount((ids.long() // 32).flatten(), minlength=8)
            ls = 32 * int(pairs.argmax().item())
            data["local_start"].fill_(ls)
            ids = kernel_fn(data, st)[2]
            torch.cuda.synchronize()
            loc = ids[(ids >= ls) & (ids < ls + 32)].long() - ls
            cnt = sorted([c for c in torch.bincount(loc, minlength=32).tolist() if c], reverse=True)
            E = len(cnt)
            res = {}
            ref_out = [t_.clone() for t_ in kernel_fn(data, st)[:2]]
            torch.cuda.synchronize()
            m0_ = _m8p_mods.get("base")
            if m0_ is not None:
                gc_ = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gc_):
                    m0_.m8p_stamp(stampb, 0)
                    m0_.m8p_stamp(stampb, 1)
                cal = []
                for _ in range(16):
                    flush.sum(); torch.cuda.synchronize(); gc_.replay(); torch.cuda.synchronize()
                    sb_ = stampb.cpu().double(); cal.append((sb_[1] - sb_[0]).item() / 1000.0)
                del gc_
                print(f"M8P {sh} stamp->stamp (empty graph) med {_stx.median(cal):.2f} us", flush=True)
            for tag in ["prod", "sk"] + sorted(_m8p_mods):
                mod = _m8p_mods.get(tag)
                skm = _m8p_mods.get("base") if tag == "sk" else mod
                if tag == "sk" and skm is None:
                    continue
                _moe8_mod = orig if tag in ("prod", "sk") else (lambda *a_, _m=mod, **k_: _m)
                try:
                    s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(s_):
                        for _ in range(2):
                            kernel_fn(data, st)
                    torch.cuda.current_stream().wait_stream(s_); torch.cuda.synchronize()
                    g = torch.cuda.CUDAGraph()
                    if mod is not None:
                        o_ = kernel_fn(data, st)[:2]
                        torch.cuda.synchronize()
                        dif = max(((o_[i_].float() - ref_out[i_].float()).norm() / ref_out[i_].float().norm().clamp_min(1e-30)).item() for i_ in range(2))
                        print(f"M8P {sh} {tag:4s} output rel diff vs prod {dif:.2e}", flush=True)
                    with torch.cuda.graph(g):
                        if skm is not None:
                            skm.m8p_stamp(stampb, 0)
                        kernel_fn(data, st)
                        if skm is not None:
                            skm.m8p_stamp(stampb, 1)
                    torch.cuda.synchronize()
                    if mod is not None:
                        mod.moe8_trace(tr)
                    acc = {sl: ([], [], []) for sl in _M8P_ORDER}
                    evs, tails, l0s, rates, spans, rels, lays = [], [], [], [], [], [], []
                    rcs = {k_: [] for k_ in _M8P_RCN}
                    for r_ in range(_M8P_REPS):
                        flush.sum()
                        torch.cuda.synchronize()
                        a_, b_ = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        a_.record(); g.replay(); b_.record(); torch.cuda.synchronize()
                        evs.append(a_.elapsed_time(b_) * 1e3)
                        if mod is None:
                            continue
                        mod.moe8_trace(tr)
                        v = tr[:264 * 64].view(264, 64).double()
                        vc = tr[264 * 64:].view(264, 16).double()
                        e0 = v[:G, 0]
                        if not bool((e0 > 0).any()):
                            continue
                        t0 = e0[e0 > 0].min()
                        sb = stampb.cpu().double()
                        l0s.append((t0 - sb[0]).item() / 1000.0)
                        ex = v[:G, 60]
                        ex = ex[ex > 0]
                        if len(ex):
                            tails.append((sb[1] - ex.max()).item() / 1000.0)
                        lays.append((sb[1] - sb[0]).item() / 1000.0)
                        rl = v[:G, 40]
                        if bool((rl > 0).any()):
                            rels.append((rl[rl > 0].min() - e0[e0 > 0].max()).item() / 1000.0)
                        ok_ = (vc[:G, 7] > 0) & (vc[:G, 8] > 0) & (v[:G, 0] > 0) & (v[:G, 60] > 0) & (vc[:G, 0] > 0)
                        if bool(ok_.any()):
                            cpn = ((vc[:G, 8] - vc[:G, 7]) / (v[:G, 60] - v[:G, 0]))[ok_]
                            for k_ in _M8P_RCN:
                                okk = ok_ & (vc[:G, k_] > 0)
                                if bool(okk.any()):
                                    dd = ((vc[:G, k_] - vc[:G, 0]) / ((vc[:G, 8] - vc[:G, 7]) / (v[:G, 60] - v[:G, 0])))[okk] / 1000.0
                                    rcs[k_].append(dd.median().item())
                        for sl in _M8P_ORDER:
                            col = v[:G, sl]
                            col = col[col > 0]
                            if len(col) == 0:
                                continue
                            d = (col - t0) / 1000.0
                            acc[sl][0].append(d.min().item()); acc[sl][1].append(d.median().item()); acc[sl][2].append(d.max().item())
                        w2e = None
                        for sl in (34, 33, 32):
                            col = v[:G, sl]
                            if bool((col > 0).any()):
                                w2e = col[col > 0].max(); break
                        tm = v[:G, 49]
                        if w2e is not None and bool((tm > 0).any()):
                            sp = (w2e - tm[tm > 0].min()).item() / 1000.0
                            spans.append(sp)
                            rates.append(E * (W13B + W2B) / (sp * 1e-6) / 1e12)
                    md = lambda xs: _stx.median(xs) if xs else float("nan")
                    res[tag] = md(evs)
                    print(f"M8P {sh} {tag:4s}: routes {sum(cnt)} / experts {E} {cnt} ls {ls}; graph event med {md(evs):.2f} min {min(evs):.2f} us"
                          + (f"; moe8 entry {md(l0s):.2f} us after the layer-start stamp; tail (end stamp - last moe8 exit) {md(tails):.2f} us;"
                             f" first TMA -> last W2 end {md(spans):.2f} us = {md(rates):.2f} TB/s for {E * (W13B + W2B) / 1e6:.1f} MB" if mod is not None else ""),
                          flush=True)
                    if mod is not None:
                        print(f"M8P {sh} {tag:4s}   layer span (stamps) {md(lays):.2f} us; PDL release - last moe8 entry {md(rels):+.2f} us; "
                              "clock64 after the PDL wait (median CTA): " + ", ".join(f"{_M8P_RCN[k_]} {md(rcs[k_]):.3f}" for k_ in _M8P_RCN), flush=True)
                        for sl in _M8P_ORDER:
                            mn, me, mx = acc[sl]
                            if me:
                                print(f"M8P {sh} {tag:4s}   {_M8P_NAMES[sl]:18s} min {md(mn):6.2f}  med {md(me):6.2f}  max {md(mx):6.2f}", flush=True)
                    del g
                finally:
                    _moe8_mod = orig
            if "base" in res and "vb" in res:
                print(f"M8P {sh} graph event prod {res['prod']:.2f} base {res['base']:.2f} vb {res['vb']:.2f} us", flush=True)
            del data
            torch.cuda.empty_cache()
    except BaseException as e:
        import traceback as _tbk
        print("M8P probe failed:", type(e).__name__, str(e)[:500], flush=True)
        _tbk.print_exc()
    finally:
        _moe8_mod = orig
        torch.cuda.synchronize()
        del flush
        torch.cuda.empty_cache()
    print(f"M8P probe done in {_tm.time() - t_beg:.1f} s", flush=True)

def prepare(weights):'''

s = rep1(s, "\ndef prepare(weights):", PROBE)
# 3. start the traced builds at prepare's entry, run the probe at its end
p0 = s.index("def prepare(weights):\n") + len("def prepare(weights):\n")
s = s[:p0] + "    _m8p_ths = _m8p_start()\n" + s[p0:]
s = rep1(s, '''    _lt_tune(st, dev)
    print(f"prepare done in {_tp.time() - _tp0:.1f} s", flush=True)
    return st''', '''    _lt_tune(st, dev)
    try:
        _m8p_run(st, _m8p_ths)
    except BaseException as e_:
        print("M8P run error:", type(e_).__name__, str(e_)[:300], flush=True)
    print(f"prepare done in {_tp.time() - _tp0:.1f} s", flush=True)
    return st''')
assert s.splitlines()[0] == "# okc: problem=muse_decode_layer"
compile(s, out, "exec")
open(out, "w").write(s)
print(out, len(s.encode()), "bytes")
