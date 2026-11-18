# Correctness of tierA_lossless against the stock SGLang chain (baseline.py) and the harness reference.
# Per (B, layer): requests with mixed cached lengths (uniform 2,000..131,000; request 1 has 1,500 < the sliding window;
# for B >= 3 the last request is a CUDA-graph padding entry: 1 cached token, page-table row of zeros, cache_loc 0),
# page table padded to 131,072 columns (zeros, as SGLang's req_to_token), each request's tokens on consecutive rows.
# Checks: (a) new K/V cache rows bit-identical to the stock chain's (padding request excluded: its 8 tokens all write
# row 0); (b) output relative L2 / max abs vs the FP32 reference (bf16 queries, attending the written rows), next to
# the stock chain's and to the reference's own error with FP8 E4M3 queries (padding request excluded); (c) no NaN/Inf
# anywhere, including the padding request and the short request; (d) two runs bitwise identical (padding excluded).
# Usage: python test_lossless.py [--batches 1,2,...] [--layers sliding,full] [--tag NAME]
import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import reference as R  # noqa: E402  (harness copy)
import tierA_lossless as T  # noqa: E402
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("baseline_stock", os.path.join(ROOT, "baseline.py"))
BASE = importlib.util.module_from_spec(spec)
spec.loader.exec_module(BASE)

ap = argparse.ArgumentParser()
ap.add_argument("--batches", default="1,2,3,4,5,6,7,8,10,12,16,20,24,28,32")
ap.add_argument("--layers", default="sliding,full")
ap.add_argument("--extra", default="1short", help="extra cases: 1short = B1 with a 1,500-token context")
ap.add_argument("--tag", default="test")
ap.add_argument("--no-lean8s", action="store_true")
args = ap.parse_args()
T.USE_LEAN8S = not args.no_lean8s
PT_W = 131072
FP8 = torch.float8_e4m3fn


def make(batch, layer, seed, short_b1=False):
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(seed)
    s = torch.randint(2000, 131001, (batch,), generator=g, device=dev)
    if batch >= 2:
        s[1] = 1500
    if short_b1:
        s[0] = 1500
    pad = batch >= 3
    if pad:
        s[-1] = 1
    n = (s + 8).tolist()
    total = 1 + sum(n)                       # row 0: SGLang's padding slot
    hkv, hq = 2, 16
    k_cache, v_cache = R._fill_cache(g, (total, 1, hkv, 64), dev, 1.0, seed, "soft", layer)
    page_table = torch.zeros((batch, PT_W), dtype=torch.int32, device=dev)
    base = 1
    for b in range(batch):
        if pad and b == batch - 1:
            continue                          # padding entry: row of zeros
        page_table[b, :n[b]] = torch.arange(base, base + n[b], dtype=torch.int32, device=dev)
        base += n[b]
    q = (2 * torch.randn((batch, 8, hq, 64), generator=g, device=dev)).to(torch.bfloat16)
    k_new = (2 * torch.randn((batch, 8, hkv, 64), generator=g, device=dev)).to(torch.bfloat16)
    v_new = torch.randn((batch, 8, hkv, 64), generator=g, device=dev).to(torch.bfloat16)
    gate = torch.randn((batch, 8, hq * 64), generator=g, device=dev).to(torch.bfloat16)
    qkv = torch.cat([q.flatten(2), k_new.flatten(2), v_new.flatten(2), gate], -1)
    positions = (s[:, None] + torch.arange(8, device=dev)).reshape(-1)
    cache_loc = torch.gather(page_table.long(), 1, positions.view(batch, 8)).reshape(-1)
    if pad:
        positions.view(batch, 8)[-1] = torch.arange(1, 9, device=dev)
    return {
        "qkv": qkv, "positions": positions, "cache_loc": cache_loc, "cache_seqlens": (s + 8).to(torch.int32),
        "cu_seqlens_q": torch.arange(0, batch * 8 + 1, 8, dtype=torch.int32, device=dev), "scheduler_metadata": None,
        "k_cache": k_cache, "v_cache": v_cache,
        "k_scale": torch.tensor(1.0, device=dev), "v_scale": torch.tensor(1.0, device=dev),
        "page_table": page_table, "seq_lens": s.to(torch.int32),
        "config": {"batch": batch, "q_len": 8, "num_q_heads": hq, "num_kv_heads": hkv, "head_dim": 64, "page_size": 1,
                   "window": 2048 if layer == "sliding" else 0, "rope_theta": 500000.0 if layer == "sliding" else 0.0,
                   "qk_scale_factor": R.QK_SCALE_FACTOR, "sm_scale": R.SM_SCALE, "kv_scale": 1.0},
    }, pad


def new_rows(data):
    loc = data["cache_loc"]
    kf = data["k_cache"].view(torch.uint8).view(-1, 128)
    vf = data["v_cache"].view(torch.uint8).view(-1, 128)
    return kf[loc].clone(), vf[loc].clone()


def set_rows(data, k, v):
    loc = data["cache_loc"]
    data["k_cache"].view(torch.uint8).view(-1, 128)[loc] = k
    data["v_cache"].view(torch.uint8).view(-1, 128)[loc] = v


def err(out, ref):
    d = (out.float() - ref.float())
    return float(d.norm() / ref.float().norm()), float(d.abs().max())


cases = []
for b in [int(x) for x in args.batches.split(",")]:
    for layer in args.layers.split(","):
        cases.append((b, layer, False))
if "1short" in args.extra:
    for layer in args.layers.split(","):
        cases.append((1, layer, True))
results = []
out_path = os.path.join(HERE, f"{args.tag}.json")
for b, layer, short in cases:
    data, pad = make(b, layer, 1000 + 2 * b + (layer == "full") + (500 if short else 0), short)
    real = slice(0, b - 1) if pad else slice(0, b)
    k0, v0 = new_rows(data)
    out_s = BASE.kernel_fn(data)
    torch.cuda.synchronize()
    ks, vs = new_rows(data)
    set_rows(data, k0, v0)
    out_t = T.kernel_fn(data)
    torch.cuda.synchronize()
    kt, vt = new_rows(data)
    set_rows(data, k0, v0)
    out_t2 = T.kernel_fn(data)
    torch.cuda.synchronize()
    nreal = (b - 1 if pad else b) * 8
    a_k = int((ks[:nreal] != kt[:nreal]).sum())
    a_v = int((vs[:nreal] != vt[:nreal]).sum())
    finite = bool(torch.isfinite(out_t.float()).all())
    finite_pad = bool(torch.isfinite(out_t[-1].float()).all()) if pad else None
    det = bool(torch.equal(out_t[real], out_t2[real]))
    # reference on the written rows (identical for both when (a) holds)
    set_rows(data, kt, vt)
    kw = kt.view(FP8).view(b, 8, 2, 64)
    vw = vt.view(FP8).view(b, 8, 2, 64)
    ref = R.ref_kernel(data, new_kv=(kw, vw))[0].to(torch.bfloat16)
    ref8 = R.ref_kernel(data, torch.float8_e4m3fn, new_kv=(kw, vw))[0].to(torch.bfloat16)
    e_t = err(out_t[real], ref[real])
    e_s = err(out_s[real], ref[real])
    e_8 = err(ref8[real], ref[real])
    short_req = 1 if b >= 2 else (0 if short else None)
    e_short = err(out_t[short_req], ref[short_req]) if short_req is not None else None
    e_short_s = err(out_s[short_req], ref[short_req]) if short_req is not None else None
    kern, K, C = T.plan(b, layer == "sliding")
    row = dict(batch=b, layer=layer, short_b1=short, plan=(["attn8", "attn8w", "lean8s"][kern], K, C),
               seq_lens=data["seq_lens"].tolist(), k_rows_diff_bytes=a_k, v_rows_diff_bytes=a_v, finite=finite,
               finite_pad=finite_pad, deterministic=det, err_tierA=e_t, err_stock=e_s, err_ref_e4m3q=e_8,
               err_short_tierA=e_short, err_short_stock=e_short_s)
    results.append(row)
    print(f"B{b:<2d} {layer:7s}{' short' if short else ''} plan {row['plan']} | K/V rows diff bytes {a_k}/{a_v} | "
          f"finite {finite} pad {finite_pad} | det {det} | tierA rel {e_t[0]:.4f} max {e_t[1]:.4f} | stock rel "
          f"{e_s[0]:.4f} max {e_s[1]:.4f} | ref-e4m3q rel {e_8[0]:.4f}"
          + (f" | short req tierA {e_short[0]:.4f} stock {e_short_s[0]:.4f}" if e_short else ""), flush=True)
    json.dump(results, open(out_path, "w"), indent=1)
    del data, out_s, out_t, out_t2, ref, ref8
    torch.cuda.empty_cache()
ok = all(r["k_rows_diff_bytes"] == 0 and r["v_rows_diff_bytes"] == 0 and r["finite"] and r["deterministic"]
         and r["err_tierA"][0] <= max(0.03, 2.5 * r["err_ref_e4m3q"][0] + 0.015) for r in results)
print("ALL_OK" if ok else "SOME_FAILED", "->", out_path)
