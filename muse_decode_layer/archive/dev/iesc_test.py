"""v367 inline-escape check: wgemmc on the pooler + router tiles (inline escapes) vs fp64 h @ pr.T, T = 1 / 8 / 16 / 32."""
import sys, importlib.util, torch
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import run as H
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
router = w["router"].float(); hi = router.to(torch.bfloat16); lo = (router - hi.float()).to(torch.bfloat16)
pr = torch.cat([w["pooler"], hi, lo], 0).contiguous()
for inline in (False, True):
    tiles, eo, es = L._ct_compress(pr, inline=inline)
    print("inline", inline, "overflow escapes", int(eo[-1]), "header escapes", int(((tiles[:, 12288 + 4:12288 + 8].contiguous().view(torch.int32) != 0)).sum()))
ext = L._load()
tiles, eo, es = L._ct_compress(pr, inline=True)
for T in (1, 8, 16, 32):
    x = torch.randn((T, 8192), device="cuda").to(torch.bfloat16)
    ND = 4096
    out0 = torch.zeros((T, ND), device="cuda"); out1 = torch.zeros((T, 256), device="cuda")
    ext.wgemmc(tiles, eo, es, x, out0, out1, ND + 512, ND, 256, torch.empty(0, device="cuda"), 4, torch.empty(0, dtype=torch.int32, device="cuda"))
    torch.cuda.synchronize()
    r = x.double() @ pr.double().t()
    r0, r1 = r[:, :ND], r[:, ND:ND + 256] + r[:, ND + 256:]
    e0 = ((out0.double() - r0).norm() / r0.norm()).item(); e1 = ((out1.double() - r1).norm() / r1.norm()).item()
    m0 = ((out0.double() - r0).abs().max() / r0.abs().max()).item()
    print(f"T={T}: pooler rel L2 {e0:.2e} max {m0:.2e}  router rel L2 {e1:.2e}", flush=True)
# sensitivity: header counts zeroed -> inline escapes NOT patched (stand-ins stay)
t2 = tiles.clone()
t2[:, 12288 + 4:12288 + 8] = 0
x = torch.randn((8, 8192), device="cuda").to(torch.bfloat16)
out0 = torch.zeros((8, 4096), device="cuda"); out1 = torch.zeros((8, 256), device="cuda")
ext.wgemmc(t2, eo, es, x, out0, out1, 4096 + 512, 4096, 256, torch.empty(0, device="cuda"), 4, torch.empty(0, dtype=torch.int32, device="cuda"))
torch.cuda.synchronize()
r = x.double() @ pr.double().t()
print(f"UNPATCHED T=8: pooler rel L2 {((out0.double() - r[:, :4096]).norm() / r[:, :4096].norm()).item():.2e} max {((out0.double() - r[:, :4096]).abs().max() / r[:, :4096].abs().max()).item():.2e}")
