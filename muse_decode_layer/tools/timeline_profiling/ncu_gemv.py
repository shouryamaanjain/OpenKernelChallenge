import sys, torch
sys.path.insert(0, "/work/muse_decode_layer/dev")
from gemv_mma import mod, pack_bf16
N, K, T, nw, u, mode = (int(a) for a in sys.argv[1:7])
w = (torch.randn(N, K, device="cuda") / K ** 0.5).to(torch.bfloat16)
wp = pack_bf16(w)
x = torch.randn(T, K, device="cuda").to(torch.bfloat16)
KB = min(K, 98304 // max(8, ((T + 7) // 8) * 8) // 1024 * 1024)
while K % KB: KB -= 1024
out = torch.zeros(T, N, device="cuda")
m = mod()
for _ in range(3):
    m.gemv_mma(wp, x, out, KB, nw, u, mode)
torch.cuda.synchronize()
