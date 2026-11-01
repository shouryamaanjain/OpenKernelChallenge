# Fraction of (warp of 16 rows, 64-key tile) steps where some row's running reference must grow, for lag thresholds T (eighths).
import sys, json, importlib.util, torch, math
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
cases = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
for ci in [int(x) for x in sys.argv[1].split(",")]:
    case = {k: v for k, v in cases[ci].items() if k not in ("load", "weight")}
    seed = case.pop("seed"); data = ref.generate_input(**case, seed=seed, device="cuda")
    cfg = data["config"]; L = cfg["q_len"]; B = cfg["batch"]; hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    qkv = data["qkv"].float()
    q = qkv[..., : hq * 64].reshape(B, L, hq, 64)
    q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + 1e-6) * 5.473
    kc = data["k_cache"].float().view(-1, hkv, 64) * float(data["k_scale"])
    pt, sl = data["page_table"], data["seq_lens"]
    res = {T: [0, 0] for T in (1, 4, 6)}
    for b in range(min(B, 4)):
        s = int(sl[b]); n = s if not cfg["window"] else min(s, cfg["window"])
        rows = pt[b, s - n:s].long()
        K = kc[rows]
        for h in range(hkv):
            qh = q[b, :, h * 8:(h + 1) * 8].permute(1, 0, 2).reshape(-1, 64)   # 64 rows (head-major like the kernel's row order is irrelevant here)
            S8 = (qh @ K[:, h].T) / 8.0 * 1.4426950408889634 * 8   # eighths of a log2 unit
            nt = S8.shape[1] // 64
            S8 = S8[:, : nt * 64].reshape(S8.shape[0], nt, 64).amax(-1)   # tile max per row [rows, nt]
            for T in res:
                R = torch.full((S8.shape[0],), -1e9, device=S8.device)
                fires = torch.zeros(nt, 4, dtype=torch.bool, device=S8.device)
                for it in range(nt):
                    m = torch.ceil(S8[:, it])
                    grow = m > R + (T - 1)            # T = 1: grow on any increase of >= 1/8 (current policy)
                    R = torch.where(grow, m, R)
                    fires[it] = grow.view(4, 16).any(-1)
                res[T][0] += int(fires[1:].sum()); res[T][1] += (nt - 1) * 4   # skip the first tile (always sets R)
    print(cases[ci]["load"], cases[ci]["layer"], " ".join(f"lag<{T}/8: {res[T][0] / res[T][1]:.3f}" for T in res), flush=True)
