# og: swap-AB SS-wgmma GEMM for the o projection (scratch/agent_o/og_body.cu). Integration helpers:
#   src  = og_source(cands)           CUDA source with the instantiation list (append to the extension's cuda_sources)
#   CPP  = OG_CPP                     C++ declaration (add "og_run" to functions)
#   wpk  = pack_w(W["o"])             prepare(): W [8192, 1024] -> [128][16][64 x 64] pre-swizzled k-block tiles (WP=1)
#   og_call(ext, w, wpk, x, out, cand, nodbg)   kernel_fn: cand = (NT, NWG, KQ, STG, WP); needs m <= NT
# Tuner candidates (H100 graph-replay times, cold L2, same run as the current picks):
#   m=128: (128, 1, 1, 8, 1) 6.56 | (128, 1, 1, 8, 0) 6.62 | (128, 1, 1, 9, 1) 6.66 | (128, 1, 2, 8, 1) 6.69  vs lt 7.07, mm 7.10
#   m=256: (256, 1, 1, 5, 1) 7.74  vs lt 7.78, mm 8.22
#   m=32:  (32, 1, 2, 16, 1) 5.92 | (32, 1, 1, 16, 0) 5.95  vs ol 5.89 (no gain)
import os
import torch

D = os.path.dirname(os.path.abspath(__file__))
OG_CPP = ("void og_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t NWG, int64_t KQ, int64_t STG, "
          "int64_t WP, torch::Tensor dbg, int64_t abl, int64_t MW, int64_t CL);")
CANDS = {
    32: [(32, 1, 2, 16, 1), (32, 1, 1, 16, 0)],
    128: [(128, 1, 1, 8, 1), (128, 1, 1, 8, 0), (128, 1, 1, 9, 1), (128, 1, 2, 8, 1)],
    256: [(256, 1, 1, 5, 1)],
}


def og_source(cands):
    lst = " ".join(dict.fromkeys(f"OGL({nt}, {nwg}, {kq}, {stg}, {wp}, 0, 1, 1)" for nt, nwg, kq, stg, wp in cands))
    body = open(os.path.join(D, "og_body.cu")).read().replace("// @@WGSS@@", open(os.path.join(D, "wgss_all.inc")).read())
    return "#define OG_LIST " + lst + "\n" + body


def pack_w(w):
    """[N, K] bf16 -> [N / 64][K / 64][64 rows][64 k], each 8 KB tile in the 128B-swizzle layout (16 B chunk c of row r
    stored at chunk c ^ (r % 8)), so one 8 KB bulk copy lands it ready for the wgmma descriptor. Lossless permutation."""
    N, K = w.shape
    KB = K // 64
    t = w.contiguous().view(N // 64, 64, KB, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(64, device=w.device)
    srcc = torch.arange(8, device=w.device)[None, :] ^ (r[:, None] % 8)
    return torch.gather(t, 3, srcc.view(1, 1, 64, 8, 1).expand(N // 64, KB, 64, 8, 8)).contiguous()


def og_call(ext, w, wpk, x, out, cand, nodbg):
    NT, NWG, KQ, STG, WP = cand
    ext.og_run(wpk if WP else w, x, out, NT, NWG, KQ, STG, WP, nodbg, 0, 1, 1)


if __name__ == "__main__":   # self-check: python scratch/agent_o/og.py (inside the container)
    import sys
    sys.path.insert(0, "/work/muse_bf16_proj")
    import reference as ref
    from torch.utils.cpp_extension import load_inline
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    allc = [c for v in CANDS.values() for c in v]
    ext = load_inline("og_selfcheck", cpp_sources=OG_CPP, cuda_sources=og_source(allc), functions=["og_run"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
    W = ref.generate_weights(ref.WEIGHTS_SEED)["o"].contiguous()
    wpk = pack_w(W)
    nodbg = torch.empty(0, dtype=torch.int64, device="cuda")
    for m in (32, 33, 100, 128, 129, 200, 256):
        b = 32 if m <= 32 else (128 if m <= 128 else 256)
        for cand in CANDS[b]:
            data = ref.generate_input(m, "o", seed=3)
            out = torch.empty((m, 8192), dtype=torch.bfloat16, device="cuda")
            og_call(ext, W, wpk, data["x"], out, cand, nodbg)
            torch.cuda.synchronize()
            ok, msg = ref.check_implementation(data, out, {"o": W})
            print(f"m={m} og{cand}: {'PASS' if ok else 'FAIL'} {msg}")
