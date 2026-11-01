# Fraction of (row, 64-key tile) pairs whose scores reach more than D log2 units below the row's running max, on scored inputs.
import sys, json, importlib.util, torch, math
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
cases = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
for ci in [int(x) for x in sys.argv[1].split(",")]:
    case = {k: v for k, v in cases[ci].items() if k not in ("load", "weight")}
    seed = case.pop("seed"); data = ref.generate_input(**case, seed=seed, device="cuda")
    cfg = data["config"]; L = cfg["q_len"]; B = cfg["batch"]; hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    qkv = data["qkv"].float()   # [B, L, ...]
    q = qkv[..., : hq * 64].reshape(B, L, hq, 64)
    q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + 1e-6) * 5.473   # rmsnorm * 5.473 (no weight); full layers: no RoPE
    kc = data["k_cache"].float().view(-1, hkv, 64) * float(data["k_scale"])
    pt, sl = data["page_table"], data["seq_lens"]
    D = [6, 10, 14, 18]
    tot = 0; hits = {d: 0 for d in D}
    for b in range(min(B, 2)):
        s = int(sl[b]); n = s if not cfg["window"] else min(s, cfg["window"])
        lo = s - n
        rows = pt[b, lo:s].long()
        K = kc[rows]   # [n, hkv, 64]
        for h in range(hkv):
            qh = q[b, :, h * 8:(h + 1) * 8].reshape(-1, 64)        # [L*8, 64]
            S = (qh @ K[:, h].T) / 8.0 * 1.4426950408889634     # log2 units
            nt = S.shape[1] // 64
            S = S[:, : nt * 64].reshape(S.shape[0], nt, 64)
            run = torch.cummax(S.amax(-1), dim=1).values          # running max per row after each tile
            gap = run - S.amin(-1)                                # max - tile min (log2)
            tot += gap.numel()
            for d in D: hits[d] += int((gap > d).sum())
    print(cases[ci]["load"], cases[ci]["layer"], "tiles", tot, " ".join(f"gap>{d}: {hits[d] / tot:.3f}" for d in D), flush=True)
