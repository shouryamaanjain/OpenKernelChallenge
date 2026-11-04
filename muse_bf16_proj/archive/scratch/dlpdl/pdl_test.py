# Local (H100) test of dl_rd_pdl_patch.py on the decode layer's rd copy: pooler-shaped rd (N 4096, K 8192, T 1 / 8)
# behind a mock PDL predecessor (spins SPIN us, triggers launch_dependents at entry), cold L2 (harness flush) before
# every replay, CUDA graph [mock, rd]. Reports rd's increment over the mock-only graph per variant v (code bits 60-62).
# Timing only: random weight bytes, no escape records (0xFFFFFFFF).   (container: python scratch/dlpdl/pdl_test.py)
import sys, os, fcntl, statistics, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dl_rd_pdl_patch import patch_uk
from torch.utils.cpp_extension import load_inline
SRCF = '/work/muse_decode_layer/sub_f48xp2.py' if os.path.exists('/work/muse_decode_layer/sub_f48xp2.py') else '/home/ubuntu/okc-work/muse_decode_layer/sub_f48xp2.py'
t = open(SRCF).read()
a = t.index('UK_SRC = r"""') + len('UK_SRC = r"""'); b = t.index('"""', a)
uk = patch_uk(t[a:b])
ca = t.index('UK_CPP = """') + len('UK_CPP = """'); cb = t.index('"""', ca)
cpp = t[ca:cb]
BASEC = 9007199263130341   # 741 + VE + LEAN (the layer's qkv m=8 word; pooler T=1 / 8 shape-compatible: RDX(1, 1, 16, 1, 8))
VS = [0, 1, 3, 4, 5]
extra = "".join(f" RDX(1, 1, 16, 1, 8, {BASEC | (v << 60)})" for v in VS if v)
i = uk.index("#define RD_XLIST "); j = uk.index("\n", i)
uk = uk[:j] + extra + uk[j:]
uk += r'''
__global__ void mock_pred_k(float* buf, long long ns, int trig) {
  if (trig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  long long t0, t1; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1)); } while (t1 - t0 < ns);
  if (threadIdx.x == 0) buf[blockIdx.x] = (float)(t1 - t0);
}
void mock_pred(torch::Tensor buf, int64_t ns, int64_t trig, int64_t grid) {
  mock_pred_k<<<(unsigned)grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(buf.data_ptr<float>(), ns, (int)trig);
}
'''
cpp += "\nvoid mock_pred(torch::Tensor buf, int64_t ns, int64_t trig, int64_t grid);\n"
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
M = load_inline("bf16proj_dlpdl_test", cpp_sources=cpp, cuda_sources=uk, functions=["rd_run", "mock_pred"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
N, K = 4096, 8192
KB = K // 64
SPIN = float(os.environ.get("SPIN", "3.0"))
MS = [int(v) for v in os.environ.get("MS", "1,8").split(",")]
w = torch.randint(0, 255, (N * K * 3 // 2,), dtype=torch.uint8, device='cuda')
NW = 16
esc = torch.full(((N // 16) * NW * 16 + 64,), -1, dtype=torch.int32, device='cuda')
buf = torch.zeros(1024, device='cuda')
fl = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
base = 0x3B
def graph(fn):
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
def span(g, reps=201):
    ts = []
    for _ in range(reps):
        fl.sum()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); g.replay(); e1.record(); ts.append((e0, e1))
    torch.cuda.synchronize()
    return statistics.median(e0.elapsed_time(e1) * 1e3 for e0, e1 in ts)
with open('/work/.gpu.lock' if os.path.exists('/work') else '/tmp/gpu.lock', 'w') as lf:
    fcntl.flock(lf, fcntl.LOCK_EX)
    for m in MS:
        x = torch.randn(m, K, device='cuda').to(torch.bfloat16)
        out = torch.empty(m, N, device='cuda', dtype=torch.bfloat16)
        run = lambda v: M.rd_run(w, x, out, esc, KB, base, 1, 1, 16, 1, 1, BASEC | (v << 60))
        for v in VS: run(v)
        torch.cuda.synchronize()
        g_mock = graph(lambda: M.mock_pred(buf, int(SPIN * 1000), 1, 132))
        g_triv = graph(lambda: buf.add_(1))
        res = {}
        for rnd in range(3):   # interleave rounds
            tm, tt = span(g_mock), span(g_triv)
            for v in VS:
                gv = graph(lambda v=v: (M.mock_pred(buf, int(SPIN * 1000), 1, 132), run(v)))
                ga = graph(lambda v=v: run(v))
                res.setdefault(v, []).append((span(gv) - tm, span(ga) - tt))
        print(f"T={m} SPIN={SPIN} us: mock-only {tm:.2f} us", flush=True)
        for v in VS:
            inc = statistics.median(r[0] for r in res[v]); alone = statistics.median(r[1] for r in res[v])
            npf = (1 << (v - 2)) if v >= 2 else 0
            print(f"   v={v} (PDL {'on' if v else 'off'}, prefetch {npf} units/warp): increment after mock {inc:6.2f} us | alone (graph - trivial) {alone:6.2f} us", flush=True)
