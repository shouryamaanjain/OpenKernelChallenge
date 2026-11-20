"""Which FP32 -> TF32 operand rounding does stock's m <= 8 router GEMM (cuBLAS, TF32 allowed) use?
Compares F.linear(x, w) against FP64 products of x, w rounded to TF32 three ways."""
import torch
import torch.nn.functional as F

torch.set_float32_matmul_precision("high")


def tf32(t, mode):
    i = t.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    if mode == "trunc":
        r = i & ~0x1FFF
    elif mode == "rna":  # nearest, ties away from zero
        r = (i + 0x1000) & ~0x1FFF
    else:  # rne: nearest, ties to even
        r = (i + 0xFFF + ((i >> 13) & 1)) & ~0x1FFF
    r = torch.where(r >= 2**31, r - 2**32, r).to(torch.int32)
    return r.view(torch.float32)


for m in (1, 2, 4, 8):
    x = torch.randn(m, 8192, device="cuda")
    w = torch.randn(256, 8192, device="cuda") * 0.01
    stock = F.linear(x, w).double()
    scale = x.double().abs() @ w.double().abs().t()
    res = {}
    for mode in ("none", "trunc", "rna", "rne"):
        xr, wr = (x, w) if mode == "none" else (tf32(x, mode), tf32(w, mode))
        ref = xr.double() @ wr.double().t()
        res[mode] = float(((stock - ref).abs() / scale).max())
    print(f"m={m}: max |stock - ref| / sum|xw| :", "  ".join(f"{k} {v:.2e}" for k, v in res.items()))
