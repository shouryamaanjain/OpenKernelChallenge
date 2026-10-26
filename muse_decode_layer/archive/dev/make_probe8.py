"""dev/probe8.py = <src> + an H200 MoE knob sweep at import: the moe kernel alone (random NVFP4 weights, synthetic routings
with the scored shapes' local per-expert token counts), cold-L2 graph replays, for several schedule knobs made runtime:
ach_max, wf_max, ke, WMIN, DQ_PER_CTA, W-cost scale. Prints PROBE lines into the run log.
usage: python make_probe8.py src.py out.py"""
import re, sys
SRC, OUT = sys.argv[1], sys.argv[2]
s = open(SRC).read()


def sub1(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:100])
    s = s.replace(old, new)


s = re.sub(r"muse_layer_v[0-9]+", "muse_layer_p8", s)
# runtime knobs: WMIN, DQ_PER_CTA, W-cost scale (device globals)
sub1("constexpr int WMIN = 9;                      // experts with at least this many tokens take the W path",
     "__device__ int g_wmin = 9;\n#define WMIN g_wmin")
sub1("constexpr int DQ_PER_CTA = 2;                // dynamic pool: A units per CTA (at most a quarter of the phase's)",
     "__device__ int g_dq = 2;\n#define DQ_PER_CTA g_dq")
sub1("""__device__ __forceinline__ int wcost(int nv) {  // schedule cost of a W unit (16 m-tiles x full K) by token variant
  return nv <= 16 ? WC16 : nv <= 32 ? WC32 : nv <= 48 ? WC48 : WC64;""",
     """__device__ int g_wcs10 = 10;
__device__ __forceinline__ int wcost(int nv) {  // schedule cost of a W unit (16 m-tiles x full K) by token variant
  return (nv <= 16 ? WC16 : nv <= 32 ? WC32 : nv <= 48 ? WC48 : WC64) * g_wcs10 / 10;""")
# host knobs: replace the cached getenv statics with globals settable from python
sub1("  static int wf_max = -1;\n", "  static int wf_max = -1; wf_max = g_h_wf;\n")
sub1("  static int ach_max = -1;\n", "  static int ach_max = -1; ach_max = g_h_ach;\n")
sub1("  static int ke = -1;\n", "  static int ke = -1; ke = g_h_ke;\n")
i = s.index("void moe_forward(torch::Tensor x,")
s = s[:i] + "static int g_h_wf = 32, g_h_ach = 32, g_h_ke = 2;\n" + s[i:]
old2 = 'extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"], verbose=False)\n    return _moe'
sub1(old2, 'extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"], verbose=False)\n    return _moe')
sub1('functions=["moe_forward"],', 'functions=["moe_forward", "moe_set_knobs"],')
i = s.index('MOE_CPP = """')
j = s.rindex('"""', 0, i)
s = s[:j] + '''
void moe_set_knobs(int64_t wf, int64_t ach, int64_t ke, int64_t wmin, int64_t dq, int64_t wcs10) {
  g_h_wf = (int)wf; g_h_ach = (int)ach; g_h_ke = (int)ke;
  int a = (int)wmin, b = (int)dq, c = (int)wcs10;
  cudaMemcpyToSymbol(g_wmin, &a, sizeof(int)); cudaMemcpyToSymbol(g_dq, &b, sizeof(int)); cudaMemcpyToSymbol(g_wcs10, &c, sizeof(int));
}
''' + s[j:]
sub1('MOE_CPP = """', 'MOE_CPP = """\nvoid moe_set_knobs(int64_t wf, int64_t ach, int64_t ke, int64_t wmin, int64_t dq, int64_t wcs10);')

PROBE = r'''

def _moe_probe8():
    import statistics, time, random
    t_start = time.time()
    dev = "cuda"
    mod = _moe_mod()
    g = torch.Generator(device=dev).manual_seed(5)
    E = 32
    mw1 = torch.randint(0, 256, (E, 512, 32, 1152), dtype=torch.uint8, device=dev, generator=g)
    mw2 = torch.randint(0, 256, (E, 256, 32, 1152), dtype=torch.uint8, device=dev, generator=g)
    mw1[..., 1024:] = 0x30
    mw2[..., 1024:] = 0x30
    gs = torch.ones(E, device=dev)
    postw = torch.ones(4096, device=dev)
    inter = torch.full((SIB_MAX_M * 8 + 1, 4096), -1, dtype=torch.int16, device=dev).view(torch.bfloat16)
    zbuf = torch.full((SIB_MAX_M * 8 + 1, 4096), -1, dtype=torch.int16, device=dev).view(torch.bfloat16)
    ctrl = torch.zeros((128,), dtype=torch.int32, device=dev)
    mss = torch.zeros((SIB_MAX_M * 8,), dtype=torch.float32, device=dev)
    xp = torch.zeros(((SIB_MAX_M * 8 + 64 * 160) * 8192,), dtype=torch.uint8, device=dev)
    ip = torch.zeros_like(xp)
    ls = torch.zeros((1,), dtype=torch.int32, device=dev)
    grid = torch.cuda.get_device_properties(dev).multi_processor_count
    flush = torch.ones(48 << 20, dtype=torch.float32, device=dev)
    scen = [("d1", 1, [1, 1]), ("v1", 8, [3, 3, 3, 2, 1, 1]), ("d16", 16, [11, 5, 4, 4, 2, 2, 1]),
            ("d32", 32, [23, 7, 5, 4, 4, 3, 2, 1, 1, 1]),
            ("v16", 128, [57, 22, 17, 15, 14, 13, 11, 10, 6, 5, 4, 3, 3, 2, 1, 1]),
            ("v32", 256, [103, 39, 36, 32, 26, 23, 19, 19, 10, 10, 7, 6, 3, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1])]
    # (name, wf_max, ach_max, ke, wmin, dq, wcs10)
    knobs = [("base", 32, 32, 2, 9, 2, 10), ("ach0", 32, 0, 2, 9, 2, 10), ("wf0", 0, 32, 2, 9, 2, 10),
             ("ke0", 32, 32, 0, 9, 2, 10), ("ke4", 32, 32, 4, 9, 2, 10), ("ke8", 32, 32, 8, 9, 2, 10),
             ("wmin13", 32, 32, 2, 13, 2, 10), ("wmin17", 32, 32, 2, 17, 2, 10), ("dq4", 32, 32, 2, 9, 4, 10),
             ("dq0", 32, 32, 2, 9, 0, 10), ("wfT", 256, 256, 2, 9, 2, 10)]
    rnd = random.Random(7)
    for name, T, counts in scen:
        ids = [[None] * 8 for _ in range(T)]
        fill = [0] * T
        locs = rnd.sample(range(E), len(counts))
        for e, c in zip(locs, counts):
            toks = sorted(range(T), key=lambda t: (fill[t], rnd.random()))[:c]
            for t in toks:
                ids[t][fill[t]] = e
                fill[t] += 1
        for t in range(T):
            nl = rnd.sample(range(E, 256), 8 - fill[t])
            for k in range(fill[t], 8):
                ids[t][k] = nl[k - fill[t]]
        idt = torch.tensor(ids, dtype=torch.int32, device=dev)
        wts = torch.full((T, 8), 0.125, device=dev)
        x = (torch.randn((T, 4096), generator=g, device=dev) * 0.5).to(torch.bfloat16)
        out = torch.empty((T, 4096), dtype=torch.bfloat16, device=dev)
        logits = torch.zeros((T, 256), device=dev)
        rbias = torch.zeros(256, device=dev)
        res = []
        for kn in knobs:
            mod.moe_set_knobs(*kn[1:])
            call = lambda: mod.moe_forward(x, idt, wts, ls, mw1, mw2, gs, gs, postw, inter, zbuf, out, ctrl, xp, ip, grid, 0,
                                           logits, rbias, 0, mss)
            for _ in range(2): call()
            torch.cuda.synchronize()
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                call()
            ts = []
            for r in range(11):
                flush.sum()
                e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
                e0.record(); gr.replay(); e1.record()
                torch.cuda.synchronize()
                ts.append(e0.elapsed_time(e1) * 1000.0)
            ts = ts[1:]
            res.append(f"{kn[0]} {statistics.median(ts):.1f}")
            del gr
        mod.moe_set_knobs(32, 32, 2, 9, 2, 10)
        print(f"PROBE {name} T={T}: " + " | ".join(res), flush=True)
    print(f"PROBE done in {time.time() - t_start:.0f}s", flush=True)


try:
    _moe_probe8()
except Exception as _e:
    import traceback
    print("PROBE failed:", repr(_e), traceback.format_exc()[-1500:], flush=True)
'''
s = s.rstrip("\n") + "\n" + PROBE
open(OUT, "w").write(s)
print("wrote", OUT)
