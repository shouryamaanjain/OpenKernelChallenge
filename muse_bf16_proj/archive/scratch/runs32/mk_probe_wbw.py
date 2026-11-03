# [diag] wbw: SM -> L2 write bandwidth and the write + grid barrier + read-partner exchange pattern ON THE JUDGE'S H200
# (H100: ~4.5 TB/s aggregate, 36 GB/s per CTA at 128 x 64 KB; exchange 16 KB 2.05 us, 64 KB 4.38 us). If the H200's L2
# absorbs writes much faster, split-K exchanges through L2 become viable for the m = 128 GEMMs. Timing only, no effect
# on the candidates; printed at the end of prepare().
#   python3 scratch/runs32/mk_probe_wbw.py <src.py> <dst.py> <module>
import re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
def sub1(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:80])
    s = s.replace(old, new)
sub1('''// ---- occ (scratch/occ): cluster co-residency''', r'''// ---- [diag] wbw (scratch/runs32/mk_probe_wbw.py): write bandwidth / exchange pattern, timing only ----
__global__ void __launch_bounds__(1024, 1) wbw_k(uint4* __restrict__ buf, size_t per, int mode, int* __restrict__ ctl, uint4* __restrict__ sink) {
  uint4* p = buf + (size_t)blockIdx.x * (per / 16);
  const uint4 v = make_uint4(threadIdx.x, blockIdx.x, 1u, 2u);
  for (size_t i = threadIdx.x; i < per / 16; i += blockDim.x) p[i] = v;
  if (mode == 1) {
    __syncthreads();
    if (threadIdx.x == 0) {
      __threadfence();
      const int ep = atomicAdd(ctl, 1);
      const int target = (ep / (int)gridDim.x + 1) * (int)gridDim.x;
      while (*(volatile int*)ctl < target) {}
    }
    __syncthreads();
    const uint4* q = buf + (size_t)(blockIdx.x ^ 1) * (per / 16);
    uint4 acc = make_uint4(0, 0, 0, 0);
    for (size_t i = threadIdx.x; i < per / 16; i += blockDim.x) { const uint4 u = q[i]; acc.x ^= u.x; acc.y ^= u.y; acc.z += u.z; acc.w += u.w; }
    sink[blockIdx.x * blockDim.x + threadIdx.x] = acc;
  }
}
void wbw_run(torch::Tensor buf, int64_t ctas, int64_t per, int64_t mode, torch::Tensor ctl, torch::Tensor sink) {
  wbw_k<<<(unsigned)ctas, 1024, 0, at::cuda::getCurrentCUDAStream()>>>((uint4*)buf.data_ptr(), (size_t)per, (int)mode, (int*)ctl.data_ptr(), (uint4*)sink.data_ptr());
}

// ---- occ (scratch/occ): cluster co-residency''')
sub1('''std::vector<int64_t> occ_info(int64_t threads, int64_t smem);
"""''', '''std::vector<int64_t> occ_info(int64_t threads, int64_t smem);
void wbw_run(torch::Tensor buf, int64_t ctas, int64_t per, int64_t mode, torch::Tensor ctl, torch::Tensor sink);
"""''')
sub1('''"mq_run", "wqxp_run", "occ_info"],''', '''"mq_run", "wqxp_run", "occ_info", "wbw_run"],''')
sub1('''        print(f"[occ] failed: {str(_e)[:80]}", flush=True)
    return st
''', '''        print(f"[occ] failed: {str(_e)[:80]}", flush=True)
    try:   # [diag] wbw: H200 write bandwidth / exchange (timing only)
        _ex = _get_ext()
        _buf = torch.empty(132 * (2 << 20), dtype=torch.uint8, device=dev)
        _ctl = torch.zeros(1, dtype=torch.int32, device=dev)
        _sink = torch.empty(132 * 1024 * 4, dtype=torch.int32, device=dev)
        _z = torch.zeros(1, device=dev)
        _cf = [(128, 16 << 10, 0), (128, 64 << 10, 0), (128, 256 << 10, 0), (128, 1 << 20, 0), (32, 1 << 20, 0), (8, 1 << 20, 0), (128, 16 << 10, 1), (128, 64 << 10, 1)]
        _gs = [_graph(lambda: _z.add_(1))] + [_graph(lambda c=c: _ex.wbw_run(_buf, c[0], c[1], c[2], _ctl, _sink)) for c in _cf]
        _ts = _time(_gs, reps=51)
        _out = []
        for c, t in zip(_cf, _ts[1:]):
            us = (t - _ts[0]) * 1e3
            _out.append(f"{c[0]}x{c[1] >> 10}K{'x' if c[2] else ''} {us:.2f}us {c[0] * c[1] / max(us, 1e-3) / 1e6:.2f}TB/s")
        print("[diag] wbw " + " | ".join(_out), flush=True)
        del _gs, _buf
    except Exception as _e:
        print(f"[diag] wbw failed: {str(_e)[:120]}", flush=True)
    return st
''')
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'bytes')
