"""H200 in-layer moe8 phase stamps on the CURRENT layer (fixed M8_FIXED + M8_PWC build, FR routing): out = src + the
moe8 trace host copy + routing-phase stamps (1 PDL wait, 2 tables, 56 FRB landed, 57 XLB) + a probe at the end of
prepare() that compiles the traced moe8, swaps it in, replays d1 sliding / d1 full graphs (judge-style inputs, 256 MB
flush before each replay; WARM pass without the flush too) and prints per-slot median / max over CTAs (us after the first
moe8 CTA entry). usage: python dev/make_m8il2.py src.py out.py"""
import sys
SRC, OUT = sys.argv[1:3]
s = open(SRC).read()
a = s.index('\nMOE8_SRC = r"""'); b = s.index('"""', a + 20)
src = s[a:b]


def rep(old, new):
    global src
    assert src.count(old) == 1, (src.count(old), old[:80])
    src = src.replace(old, new)


def rep1(old, new):   # first occurrence (the pw / FR routing path comes first in the kernel)
    global src
    assert src.count(old) >= 1, old[:80]
    src = src.replace(old, new, 1)


rep("void moe8_trace(torch::Tensor out) {\n}\n", """void moe8_trace(torch::Tensor out) {
#ifdef M8_TRACE
cudaMemcpyFromSymbol(out.data_ptr(), m8::g_m8tr, sizeof(unsigned long long) * 264 * 64);
static unsigned long long zeros[264 * 64] = {};
cudaMemcpyToSymbol(m8::g_m8tr, zeros, sizeof(zeros));
#endif
}
""")
rep("""} else {
asm volatile("griddepcontrol.wait;" ::: "memory");
if (p.ltrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
float* frp = reinterpret_cast<float*>(smem + ZST_OFF) + (NCW / 2) * (MAXT * ZST_LD);""", """} else {
asm volatile("griddepcontrol.wait;" ::: "memory");
if (p.ltrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
#ifdef M8_TRACE
if (lane == 0) g_m8tr[blockIdx.x * 64 + 1] = gtime();
#endif
float* frp = reinterpret_cast<float*>(smem + ZST_OFF) + (NCW / 2) * (MAXT * ZST_LD);""")
rep("""__syncwarp();
if (lane == 0) mbar_arrive_rel(bars_s + TABB * 8);
if (p.froute) {
float ssq = 0.f;
__nv_bfloat16* xb = reinterpret_cast<__nv_bfloat16*>(smem + XB_OFF);
mbar_wait(bars_s + FRB * 8, 0);""", """__syncwarp();
if (lane == 0) mbar_arrive_rel(bars_s + TABB * 8);
#ifdef M8_TRACE
if (lane == 0) g_m8tr[blockIdx.x * 64 + 2] = gtime();
#endif
if (p.froute) {
float ssq = 0.f;
__nv_bfloat16* xb = reinterpret_cast<__nv_bfloat16*>(smem + XB_OFF);
mbar_wait(bars_s + FRB * 8, 0);
#ifdef M8_TRACE
if (lane == 0) g_m8tr[blockIdx.x * 64 + 56] = gtime();
#endif""")
rep1("""for (int k = 0; k < 8; k++) sc[k] = __fdividef(1.f, 1.f + __expf(-lg[k] * 0.1767766952966369f));
""", """for (int k = 0; k < 8; k++) sc[k] = __fdividef(1.f, 1.f + __expf(-lg[k] * 0.1767766952966369f));
#ifdef M8_TRACE
if (lane == 0) g_m8tr[blockIdx.x * 64 + 44] = gtime();
#endif
""")
rep1("""uint32_t mine = k0;
""", """#ifdef M8_TRACE
if (lane == 0) g_m8tr[blockIdx.x * 64 + 45] = gtime();
#endif
uint32_t mine = k0;
""")
rep("""if (lane == 0) {
S.E = E_; S.U = U_; S.ns = u1 - u0;
if (u1 - u0 < MAXU) S.ul[u1 - u0] = UL_END;
}
}
__syncwarp();
if (lane == 0) mbar_arrive_rel(bars_s + TABB * 8);""", """if (lane == 0) {
S.E = E_; S.U = U_; S.ns = u1 - u0;
if (u1 - u0 < MAXU) S.ul[u1 - u0] = UL_END;
}
}
#ifdef M8_TRACE
if (lane == 0) g_m8tr[blockIdx.x * 64 + 46] = gtime();
#endif
__syncwarp();
if (lane == 0) mbar_arrive_rel(bars_s + TABB * 8);""")
rep("""__syncwarp();
if (lane == 0) mbar_arrive_rel(bars_s + XLB * 8);
}""", """__syncwarp();
if (lane == 0) mbar_arrive_rel(bars_s + XLB * 8);
#ifdef M8_TRACE
if (lane == 0) g_m8tr[blockIdx.x * 64 + 57] = gtime();
#endif
}""")
s = s[:a] + src + s[b:]
PROBE = r'''

def _m8il2_probe(st):
    import statistics, time, math
    from torch.utils.cpp_extension import load_inline
    t_w = time.time()
    dev = "cuda"
    m = load_inline("muse_m8il2_probe", cpp_sources=MOE8_CPP, cuda_sources=MOE8_SRC, functions=["moe8_run", "moe8c_run", "moe8_trace"],
                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DM8_TRACE", "-DM8_TRK=99", "-DM8_FIXED", "-DM8_PWC"], verbose=False)
    print(f"M8IL2 compiled in {time.time() - t_w:.0f} s", flush=True)
    G = torch.cuda.get_device_properties(dev).multi_processor_count
    tr = torch.zeros(264 * 64, dtype=torch.int64)
    flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    names = {44: "R: logits + sigmoid", 45: "R: sort done", 46: "R: tables built", 0: "entry", 1: "R: after PDL wait", 2: "R: tables ready", 56: "R: FRB (p) landed", 57: "R: XLB", 54: "P: after bar 6",
             49: "P: first TMA issued", 50: "C: dry end", 51: "C: B loads issued", 52: "C: after cluster wait", 48: "C: first stage data",
             32: "W2(0) end", 59: "C: loop end", 60: "exit"}
    for k in range(8):
        names[3 + 2 * k] = f"W13({k}) end"
    order = [0, 1, 44, 45, 46, 2, 56, 57, 54, 49, 50, 51, 52, 48] + [3 + 2 * k for k in range(8)] + [32, 59, 60]
    gen = torch.Generator(device=dev).manual_seed(4321)
    _gb = torch.Generator().manual_seed(5354)
    mean = torch.randn((8192,), generator=_gb).to(dev)
    shared = torch.randn((4, 8192), generator=_gb).to(dev)
    g_ = globals()
    old_mod = g_["_moe8_mod"]
    g_["_moe8_mod"] = lambda *a_, **k_: m
    try:
        for tag, layer in (("d1 sliding", "sliding"), ("d1 full", "full")):
            Bt, L, T, ctx = 1, 1, 1, 80000
            window = 2048 if layer == "sliding" else 0
            seq = torch.full((Bt,), ctx, dtype=torch.int64, device=dev)
            max_pages = ctx + L
            total = Bt * max_pages
            perm = torch.randperm(total, generator=gen, device=dev).to(torch.int32)
            page_table = torch.full((Bt, max_pages), -1, dtype=torch.int32, device=dev)
            page_table[0, :ctx + L] = perm[:ctx + L]
            positions = (seq[:, None] + torch.arange(L, device=dev)).reshape(-1)
            cache_loc = torch.gather(page_table.long(), 1, positions.view(Bt, L)).reshape(-1)
            kc = torch.randn((total, 1, 2, 64), generator=gen, device=dev).to(torch.float8_e4m3fn)
            vc = torch.randn((total, 1, 2, 64), generator=gen, device=dev).to(torch.float8_e4m3fn)
            coef = torch.randn((T, 4), generator=gen, device=dev)
            stream = (0.7 * mean + math.sqrt(0.9 / 4) * coef @ shared) + math.sqrt(0.1) * torch.randn((T, 8192), generator=gen, device=dev)
            attn_input = (stream * torch.rsqrt(stream.pow(2).mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
            data = {"stream": stream, "attn_input": attn_input, "positions": positions, "cache_loc": cache_loc,
                    "cache_seqlens": (seq + L).to(torch.int32), "cu_seqlens_q": torch.arange(0, T + 1, L, dtype=torch.int32, device=dev),
                    "scheduler_metadata": None, "k_cache": kc, "v_cache": vc,
                    "k_scale": torch.tensor(1.0, device=dev), "v_scale": torch.tensor(1.0, device=dev),
                    "page_table": page_table, "seq_lens": seq.to(torch.int32),
                    "local_start": torch.tensor([0], dtype=torch.int32, device=dev),
                    "config": {"batch": Bt, "q_len": L, "tokens": T, "hidden": 8192, "num_q_heads": 16, "num_kv_heads": 2,
                               "head_dim": 64, "page_size": 1, "window": window, "rope_theta": 500000.0 if window else 0.0,
                               "qk_scale_factor": 5.4730064863875, "sm_scale": 0.125, "kv_scale": 1.0, "n_experts": 256,
                               "top_k": 8, "local_experts": 32}}
            ids = kernel_fn(data, st)[2]; torch.cuda.synchronize()
            ls = 32 * int(torch.bincount((ids.long() // 32).flatten(), minlength=8).argmax().item())
            data["local_start"].fill_(ls)
            ids = kernel_fn(data, st)[2]; torch.cuda.synchronize()
            loc = ids[(ids >= ls) & (ids < ls + 32)].long() - ls
            ne = int(loc.unique().numel())
            s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s_):
                for _ in range(2):
                    kernel_fn(data, st)
            torch.cuda.current_stream().wait_stream(s_); torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                kernel_fn(data, st)
            torch.cuda.synchronize()
            for warm in (False, True):
                acc = {sl: ([], []) for sl in order}
                evs = []
                for r in range(24):
                    if warm:
                        g.replay()
                    else:
                        flush.sum()
                    torch.cuda.synchronize()
                    a_, b_ = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a_.record(); g.replay(); b_.record(); torch.cuda.synchronize()
                    evs.append(a_.elapsed_time(b_) * 1e3)
                    m.moe8_trace(tr)
                    v = tr.view(264, 64).double()
                    e0 = v[:G, 0]
                    if not bool((e0 > 0).any()):
                        continue
                    t0 = e0[e0 > 0].min()
                    for sl in order:
                        col = v[:G, sl]
                        col = col[col > 0]
                        if len(col) == 0:
                            continue
                        d = (col - t0) / 1000.0
                        acc[sl][0].append(d.median().item()); acc[sl][1].append(d.max().item())
                print(f"M8IL2 {tag} {'WARM' if warm else 'cold'}: {ne} local experts, replay event med {statistics.median(evs):.2f} us", flush=True)
                for sl in order:
                    md, mx = acc[sl]
                    if md:
                        print(f"M8IL2 {tag} {'W' if warm else 'C'}  {names[sl]:22s} med {statistics.median(md):6.2f}  max {statistics.median(mx):6.2f}", flush=True)
            del g, kc, vc, data
            torch.cuda.empty_cache()
    finally:
        g_["_moe8_mod"] = old_mod
    print(f"M8IL2 done ({time.time() - t_w:.0f} s)", flush=True)
'''
i = s.index("\n\ndef prepare(weights):")
s = s[:i] + PROBE + s[i:]
old = '    print(f"prepare done in {_tp.time() - _tp0:.1f} s", flush=True)\n    return st\n'
assert s.count(old) == 1, s.count(old)
s = s.replace(old, '    print(f"prepare done in {_tp.time() - _tp0:.1f} s", flush=True)\n    try:\n        _m8il2_probe(st)\n    except Exception as e_:\n        print("M8IL2 failed:", repr(e_)[:300], flush=True)\n    return st\n')
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print("wrote", OUT, len(s.encode()))
