# Dump the PTX of the stock Triton QK-norm kernel for the verify shapes (no GPU timing; one call each).
import os, torch
from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm, _qk_rms_norm_fwd_kernel
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ptx")
op = FusedQKNorm(head_dim=64, num_q_heads=16, num_kv_heads=2, eps=1e-5)
cs = torch.randn(1 << 12, 64, device="cuda")
for B in (1, 8, 32):
    T = 8 * B
    qkv = torch.randn(T, 2304, device="cuda").bfloat16()
    pos = torch.arange(T, device="cuda")
    op(qkv, pos, cs); op(qkv)
torch.cuda.synchronize()
n = 0
for dev, cache in _qk_rms_norm_fwd_kernel.device_caches.items() if hasattr(_qk_rms_norm_fwd_kernel, "device_caches") else []:
    for key, k in cache[0].items():
        n += 1
        open(os.path.join(out, f"qknorm_{n}.ptx"), "w").write(k.asm["ptx"])
        print(n, str(key)[:300])
print("dumped", n)
