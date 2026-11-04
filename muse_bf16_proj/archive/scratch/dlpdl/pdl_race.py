# Exactness / race check of dl_rd_pdl_patch.py: the predecessor (PDL trigger at entry) spins, then COPIES the real x
# into rd's x buffer at its very end (x holds garbage before). rd outputs for v = 1 / 3 / 4 (PDL) must equal v = 0
# (plain launch, always ordered) bitwise, in eager mode and in a CUDA graph, over several reps.
import sys, os, fcntl, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dl_rd_pdl_patch import patch_uk
from torch.utils.cpp_extension import load_inline
SRCF = '/work/muse_decode_layer/sub_f48xp2.py'
t = open(SRCF).read()
a = t.index('UK_SRC = r"""') + len('UK_SRC = r"""'); b = t.index('"""', a)
uk = patch_uk(t[a:b])
ca = t.index('UK_CPP = """') + len('UK_CPP = """'); cb = t.index('"""', ca)
cpp = t[ca:cb]
BASEC = 9007199263130341
VS = [0, 1, 3, 4]
i = uk.index("#define RD_XLIST "); j = uk.index("\n", i)
uk = uk[:j] + "".join(f" RDX(1, 1, 16, 1, 8, {BASEC | (v << 60)})" for v in VS if v) + uk[j:]
uk += r'''
__global__ void pred_k(const uint4* src, uint4* dst, int n16, long long ns) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  long long t0, t1; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1)); } while (t1 - t0 < ns);
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += gridDim.x * blockDim.x) dst[i] = src[i];
}
void pred(torch::Tensor src, torch::Tensor dst, int64_t ns) {
  const int n16 = (int)(src.numel() * src.element_size() / 16);
  pred_k<<<132, 128, 0, at::cuda::getCurrentCUDAStream()>>>((const uint4*)src.data_ptr(), (uint4*)dst.data_ptr(), n16, ns);
}
'''
cpp += "\nvoid pred(torch::Tensor src, torch::Tensor dst, int64_t ns);\n"
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
M = load_inline("bf16proj_dlpdl_race", cpp_sources=cpp, cuda_sources=uk, functions=["rd_run", "pred"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
N, K = 4096, 8192; KB = K // 64
w = torch.randint(0, 255, (N * K * 3 // 2,), dtype=torch.uint8, device='cuda')
esc = torch.full(((N // 16) * 16 * 16 + 64,), -1, dtype=torch.int32, device='cuda')
bad = 0
with open('/work/.gpu.lock', 'w') as lf:
    fcntl.flock(lf, fcntl.LOCK_EX)
    for m in (1, 8):
        xr = torch.randn(m, K, device='cuda').to(torch.bfloat16)
        xb = torch.empty_like(xr)
        outs = {v: torch.empty(m, N, device='cuda', dtype=torch.bfloat16) for v in VS}
        def chain(v):
            xb.fill_(float('nan'))   # garbage before the predecessor writes the real x
            M.pred(xr, xb, 3000)
            M.rd_run(w, xb, outs[v], esc, KB, 0x3B, 1, 1, 16, 1, 1, BASEC | (v << 60))
        for rep in range(20):
            for v in VS: chain(v)
            torch.cuda.synchronize()
            for v in VS[1:]:
                if not torch.equal(outs[v], outs[0]): bad += 1; print(f"MISMATCH eager m={m} v={v} rep={rep}")
        # graph
        gs = {}
        for v in VS:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g): chain(v)
            gs[v] = g
        for rep in range(20):
            for v in VS: gs[v].replay()
            torch.cuda.synchronize()
            for v in VS[1:]:
                if not torch.equal(outs[v], outs[0]): bad += 1; print(f"MISMATCH graph m={m} v={v} rep={rep}")
        print(f"m={m}: out[0] finite {bool(torch.isfinite(outs[0].float()).all())}", flush=True)
print("RACE CHECK", "PASS" if bad == 0 else f"FAIL ({bad})")
