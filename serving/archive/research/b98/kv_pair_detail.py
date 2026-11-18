"""Where do two trees' KV writes differ? Write-by-write comparison of RIG_DUMP_KV dumps (rank 0) of two launches that
ran the same requests in the same order (tests/run_kv_pair.sh), CPU only.
    python3 kv_pair_detail.py DIR_A DIR_B
Per write: pool, layer, rows; rows whose K or V bytes differ, their index range inside the write, and the size of the
element differences (max abs; max in bf16 ulps of the larger of the two elements). Then a summary per write size.
"""
import collections
import glob
import sys

import torch


def ulps(a, b):
    """|a - b| in units of the last place of the larger magnitude (bf16: 8 significant bits)."""
    a, b = a.float(), b.float()
    big = torch.maximum(a.abs(), b.abs()).clamp_min(1e-30)
    return (a - b).abs() / torch.exp2(torch.floor(torch.log2(big)) - 7)


def main():
    fa = sorted(glob.glob(f"{sys.argv[1]}/kv-*.pt"))
    fb = sorted(glob.glob(f"{sys.argv[2]}/kv-*.pt"))
    print(f"writes A {len(fa)}, B {len(fb)}")
    summary = collections.defaultdict(lambda: [0, 0, 0, 0.0, 0.0, set()])
    mismatched_layout = 0
    for i, (pa, pb) in enumerate(zip(fa, fb)):
        a, b = torch.load(pa), torch.load(pb)
        n = min(a["loc"].numel(), a["k"].shape[0])
        same_layout = (a["pool"] == b["pool"] and a["layer"] == b["layer"] and torch.equal(a["loc"], b["loc"])
                       and a["k"].shape == b["k"].shape)
        if not same_layout:
            mismatched_layout += 1
            print(f"write {i}: layouts differ (pool {a['pool']} / {b['pool']}, layer {a['layer']} / {b['layer']})")
            continue
        ka, kb = a["k"][:n].reshape(n, -1), b["k"][:n].reshape(n, -1)
        va, vb = a["v"][:n].reshape(n, -1), b["v"][:n].reshape(n, -1)
        rows_bad = ((ka.view(torch.uint8 if ka.dtype == torch.float8_e4m3fn else torch.int16) != kb.view(torch.uint8 if kb.dtype == torch.float8_e4m3fn else torch.int16)).any(1)
                    | (va.view(torch.uint8 if va.dtype == torch.float8_e4m3fn else torch.int16) != vb.view(torch.uint8 if vb.dtype == torch.float8_e4m3fn else torch.int16)).any(1))
        bad = int(rows_bad.sum())
        key = (a["pool"], n)
        s = summary[key]
        s[0] += 1
        s[1] += n
        s[2] += bad
        if bad:
            idx = rows_bad.nonzero().reshape(-1)
            dk = (ka[idx].float() - kb[idx].float()).abs()
            dv = (va[idx].float() - vb[idx].float()).abs()
            mabs = max(float(dk.max()), float(dv.max()))
            mulp = max(float(ulps(ka[idx], kb[idx]).max()), float(ulps(va[idx], vb[idx]).max()))
            elems = int((dk > 0).sum() + (dv > 0).sum())
            # the same difference against the row's own scale: max |diff| / max |element| of that row (K, V)
            rel = max(float((dk.max(1).values / ka[idx].float().abs().max(1).values.clamp_min(1e-30)).max()),
                      float((dv.max(1).values / va[idx].float().abs().max(1).values.clamp_min(1e-30)).max()))
            s[3] = max(s[3], mabs)
            s[4] = max(s[4], mulp)
            s[5].add(a["layer"])
            print(f"write {i}: {a['pool']} layer {a['layer']} rows {n}: {bad} rows differ (row index {int(idx.min())}..{int(idx.max())}), "
                  f"{elems} elements, max |diff| {mabs:.3e} (mean |K| {float(ka.float().abs().mean()):.3e}), max {mulp:.2f} ulps of the element, "
                  f"max |diff| / max |element| of its row {rel:.2e}")
    print(f"layouts that differ: {mismatched_layout}")
    print("summary per (pool, rows of the write): writes, rows, differing rows, max |diff|, max ulps, layers with differences")
    for (pool, n), (w, r, bad, mabs, mulp, layers) in sorted(summary.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        print(f"  {pool:34s} rows {n:6d}: {w:3d} writes, {r:8d} rows, {bad:5d} differ, max |diff| {mabs:.3e}, max {mulp:.2f} ulps, layers {sorted(layers)}")


if __name__ == "__main__":
    main()
