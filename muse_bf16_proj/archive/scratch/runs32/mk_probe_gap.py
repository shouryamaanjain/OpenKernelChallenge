# [diag] gap: where does the H200 judge time go beyond a kernel's own span? (H200 smtl2, same run: judge - RD_TL span
# = qkv m=1 +1.58, m=8 +1.29, pooler m=1 +1.49, m=8 +1.89, o m=1 +1.26, unpooler m=1 +1.13 us; the H100 gap.py: ~0.)
# Built on sub_v146 + -DRD_TL. At the end of prepare():
#   [diag] gap <layer> m=<m>: judge-style (flush + replay - x.add_ graph, median) vs the RD_TL span of the SAME replays
#     (first CTA start -> last CTA end), CTA start skew (last start - first start), gap = judge-style - span
#   [diag] lk <kind> grid/block/smem/cluster: launch-shape cost of an empty / stamping kernel (judge-style) + its span/skew
#   [diag] lks: a plain 50 MB LDG stream, judge-style vs span (is the gap rd-specific?)
#   [diag] icache n: straight-line code cold vs the trivial kernel (n FADDs per thread)
#   python3 scratch/runs32/mk_probe_gap.py <src.py> <dst.py> <module>
import re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
def sub1(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:80])
    s = s.replace(old, new)
NI = [256, 1024, 4096]
ic = ['#define LKA(r) asm volatile("add.f32 %0, %0, %1;" : "+f"(a##r) : "f"(c));',
      '#define LK8 LKA(0) LKA(1) LKA(2) LKA(3) LKA(4) LKA(5) LKA(6) LKA(7)',
      '#define LK64 LK8 LK8 LK8 LK8 LK8 LK8 LK8 LK8', '#define LK256 LK64 LK64 LK64 LK64',
      '#define LK1024 LK256 LK256 LK256 LK256', '#define LK4096 LK1024 LK1024 LK1024 LK1024']
for n in NI:
    body = f"  LK{n}"
    ic.append(f'''__global__ void lk_ic{n}(float* out, float c) {{
  float a0 = threadIdx.x, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3, a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7;
{body}
  if (threadIdx.x == 0) out[blockIdx.x] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}}''')
sub1('''// ---- occ (scratch/occ): cluster co-residency''', r'''// ---- [diag] gap / launch-shape probes (scratch/runs32/mk_probe_gap.py), timing only ----
__global__ void lk_empty(int* p) { if (p && threadIdx.x == 0 && blockIdx.x == 0) p[0] += 1; }
__global__ void lk_stamp(long long* ts) {
  long long t0; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  __syncthreads();
  if (threadIdx.x == 0) { long long t1; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1)); ts[blockIdx.x * 2] = t0; ts[blockIdx.x * 2 + 1] = t1; }
}
__global__ void lk_stream(const uint4* __restrict__ w, long long per, long long* ts, uint4* sink) {
  long long t0; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  const uint4* p = w + (size_t)blockIdx.x * per;
  uint4 acc = make_uint4(0u, 0u, 0u, 0u);
  for (long long i = threadIdx.x; i < per; i += 8 * (long long)blockDim.x) {
    uint4 v[8];
#pragma unroll
    for (int j = 0; j < 8; j++) { const long long k = i + j * (long long)blockDim.x; v[j] = k < per ? __ldg(p + k) : make_uint4(0u, 0u, 0u, 0u); }
#pragma unroll
    for (int j = 0; j < 8; j++) { acc.x ^= v[j].x; acc.y += v[j].y; acc.z ^= v[j].z; acc.w += v[j].w; }
  }
  if (acc.x == 0x9E3779B9u) sink[threadIdx.x] = acc;
  __syncthreads();
  if (threadIdx.x == 0) { long long t1; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1)); ts[blockIdx.x * 2] = t0; ts[blockIdx.x * 2 + 1] = t1; }
}
''' + "\n".join(ic) + r'''
void lk_run(int64_t kind, int64_t grid, int64_t block, int64_t smem, int64_t cl, torch::Tensor ts, torch::Tensor w, int64_t per, torch::Tensor sink) {
  auto st = at::cuda::getCurrentCUDAStream();
  void* fn = kind == 0 ? (void*)lk_empty : kind == 1 ? (void*)lk_stamp : kind == 2 ? (void*)lk_stream :''' + "".join(f" kind == {3 + i} ? (void*)lk_ic{n} :" for i, n in enumerate(NI)) + r''' (void*)lk_empty;
  if (smem > 48 * 1024) cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  int* pi = (int*)ts.data_ptr(); long long* pl = (long long*)ts.data_ptr(); float* pf = (float*)sink.data_ptr();
  const uint4* pw = (const uint4*)w.data_ptr(); uint4* ps = (uint4*)sink.data_ptr();
  float cc = 1e-7f;
  void* a0[] = {&pi}; void* a1[] = {&pl}; void* a2[] = {&pw, &per, &pl, &ps}; void* a3[] = {&pf, &cc};
  void** args = kind == 0 ? a0 : kind == 1 ? a1 : kind == 2 ? a2 : a3;
  cudaLaunchConfig_t lc = {}; lc.gridDim = dim3((unsigned)grid); lc.blockDim = dim3((unsigned)block); lc.dynamicSmemBytes = (size_t)smem; lc.stream = st;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = (unsigned)(cl > 0 ? cl : 1); at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  lc.attrs = at; lc.numAttrs = cl > 0 ? 1 : 0;
  cudaLaunchKernelExC(&lc, fn, args);
}

// ---- occ (scratch/occ): cluster co-residency''')
sub1('''std::vector<int64_t> occ_info(int64_t threads, int64_t smem);
"""''', '''std::vector<int64_t> occ_info(int64_t threads, int64_t smem);
torch::Tensor rd_tl_get(int64_t n);
void lk_run(int64_t kind, int64_t grid, int64_t block, int64_t smem, int64_t cl, torch::Tensor ts, torch::Tensor w, int64_t per, torch::Tensor sink);
"""''')
sub1('''"mq_run", "wqxp_run", "occ_info"],''', '''"mq_run", "wqxp_run", "occ_info", "rd_tl_get", "lk_run"],''')
sub1('''"-DWQX_FCS_RELAXED"]''', '''"-DWQX_FCS_RELAXED", "-DRD_TL"]''')
HOOK = r'''

GAP_SHAPES = [("qkv_gate", 1), ("qkv_gate", 8), ("qkv_gate", 16), ("pooler", 1), ("pooler", 8), ("pooler", 16), ("o", 1), ("o", 8),
              ("o", 16), ("unpooler", 1), ("unpooler", 8), ("unpooler", 16)]


def _gap_diag(st, weights):
    """[diag] gap / lk / lks / icache: judge-style time vs in-kernel span on the judge's GPU (timing only)."""
    ext = _get_ext()
    dev = weights["qkv_gate"].device
    fl = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    z = torch.zeros(1, device=dev)
    gz = _graph(lambda: z.add_(1))

    def timed(g, reps, tl=None):
        ts, spans, skews = [], [], []
        for _ in range(reps):
            before = tl[0]() if tl else None
            fl.sum()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); g.replay(); b.record(); torch.cuda.synchronize()
            ts.append(a.elapsed_time(b) * 1e3)
            if tl:
                sp = tl[1](before)
                if sp is not None:
                    spans.append(sp[0]); skews.append(sp[1])
        med = lambda v: sorted(v)[len(v) // 2] if v else float("nan")
        return med(ts), med(spans), med(skews)

    fixed, _, _ = timed(gz, 101)
    print(f"[diag] gap fixed (x.add_ graph after flush) {fixed:.2f} us", flush=True)

    def rd_tl():
        return ext.rd_tl_get(16384).view(16384, 8).clone()

    def rd_span(before):
        t = ext.rd_tl_get(16384).view(16384, 8)
        sel = (t[:, 0] != before[:, 0]) & (t[:, 0] > 0)
        tt = t[sel].double()
        if tt.shape[0] == 0:
            return None
        return float((tt[:, 4].max() - tt[:, 0].min()) / 1e3), float((tt[:, 0].max() - tt[:, 0].min()) / 1e3)

    for (layer, m) in GAP_SHAPES:
        try:
            ch = st["choice"].get((layer, m))
            if ch is None or ch[0] != "rd":
                print(f"[diag] gap {layer} m={m}: pick {ch} not rd", flush=True)
                continue
            N, K = weights[layer].shape
            n = 1024 if (layer == "unpooler" and m <= 8) else N
            x = torch.randn(m, K, device=dev).to(torch.bfloat16)
            out = torch.empty(m, n, device=dev, dtype=torch.bfloat16)
            g = _graph(lambda: _run(st, layer, ch, x, out))
            t, span, skew = timed(g, 101, (rd_tl, rd_span))
            print(f"[diag] gap {layer} m={m} {ch}: judge-style {t - fixed:.2f} | span {span:.2f} | start skew {skew:.2f} | gap {t - fixed - span:+.2f} us", flush=True)
            del g
        except Exception as e:
            print(f"[diag] gap {layer} m={m} failed: {str(e)[:160]}", flush=True)

    ts_ = torch.zeros(2 * 2048, dtype=torch.int64, device=dev)
    sink = torch.zeros(1 << 16, dtype=torch.float32, device=dev)
    buf = torch.empty(52 << 20, dtype=torch.uint8, device=dev)

    def lk_tl():
        ts_.zero_()
        return None

    def lk_span(_):
        t = ts_.view(-1, 2).double()
        t = t[t[:, 0] > 0]
        if t.shape[0] == 0:
            return None
        return float((t[:, 1].max() - t[:, 0].min()) / 1e3), float((t[:, 0].max() - t[:, 0].min()) / 1e3)

    cfgs = [(0, 1, 32, 0, 0), (0, 132, 512, 0, 0), (0, 264, 512, 0, 0), (0, 576, 128, 0, 0), (0, 132, 1024, 0, 0),
            (0, 132, 512, 100 << 10, 0), (0, 132, 384, 200 << 10, 0), (0, 264, 512, 0, 2), (0, 132, 384, 200 << 10, 2),
            (0, 576, 128, 0, 4), (1, 132, 512, 0, 0), (1, 264, 512, 0, 0), (1, 576, 128, 0, 4), (1, 132, 384, 200 << 10, 0)]
    for (kind, gr, bl, sm, cl) in cfgs:
        try:
            g = _graph(lambda kind=kind, gr=gr, bl=bl, sm=sm, cl=cl: ext.lk_run(kind, gr, bl, sm, cl, ts_, buf, 0, sink))
            t, span, skew = timed(g, 101, (lk_tl, lk_span) if kind == 1 else None)
            print(f"[diag] lk {'empty' if kind == 0 else 'stamp'} grid {gr} block {bl} smem {sm >> 10}K cl {cl}: judge-style {t - fixed:+.2f}"
                  + (f" | span {span:.2f} skew {skew:.2f}" if kind == 1 else "") + " us", flush=True)
            del g
        except Exception as e:
            print(f"[diag] lk {kind} {gr} {bl} {sm} {cl} failed: {str(e)[:120]}", flush=True)
    for (gr, bl) in [(132, 512), (264, 512), (132, 1024)]:
        try:
            per = (50 << 20) // 16 // gr
            g = _graph(lambda gr=gr, bl=bl, per=per: ext.lk_run(2, gr, bl, 0, 0, ts_, buf, per, sink))
            t, span, skew = timed(g, 101, (lk_tl, lk_span))
            print(f"[diag] lks 50 MB grid {gr} block {bl}: judge-style {t - fixed:.2f} | span {span:.2f} | start skew {skew:.2f} | gap {t - fixed - span:+.2f} us", flush=True)
            del g
        except Exception as e:
            print(f"[diag] lks {gr} {bl} failed: {str(e)[:120]}", flush=True)
    for i, n in enumerate(''' + repr(NI) + r'''):
        try:
            g1 = _graph(lambda i=i: ext.lk_run(3 + i, 132, 512, 0, 0, ts_, buf, 0, sink))
            g2 = _graph(lambda i=i: (ext.lk_run(3 + i, 132, 512, 0, 0, ts_, buf, 0, sink), ext.lk_run(3 + i, 132, 512, 0, 0, ts_, buf, 0, sink)))
            t1, _, _ = timed(g1, 101)
            t2, _, _ = timed(g2, 101)
            print(f"[diag] icache n {n} ({n * 16 >> 10} KB): cold {t1 - fixed:.2f} | second launch {t2 - t1:.2f} us", flush=True)
            del g1, g2
        except Exception as e:
            print(f"[diag] icache {n} failed: {str(e)[:120]}", flush=True)
    del buf, fl
'''
i = s.index('\ndef prepare(')
s = s[:i] + HOOK + s[i:]
sub1('''        print(f"[occ] failed: {str(_e)[:80]}", flush=True)
    return st
''', '''        print(f"[occ] failed: {str(_e)[:80]}", flush=True)
    try:   # [diag] gap / launch-shape probes (timing only)
        _gap_diag(st, weights)
    except Exception as _e:
        print(f"[diag] gap failed: {str(_e)[:120]}", flush=True)
    return st
''')
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'bytes')
