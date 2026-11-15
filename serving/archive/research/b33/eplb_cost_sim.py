"""Batch 33: online rebalancer on recorded routing, with our tree's own swap algorithm, CPU only.

    docker exec -e CUDA_VISIBLE_DEVICES= -w /tmp okc-serve nice -n 19 python3 \
        /work/serving/research/b33/eplb_cost_sim.py [--files place1,gen1] [--policies ...]

Stream: the recorded prompts in order (routes_long_place1 then routes_long_gen1: 41 prompts of 30K-74K tokens), each cut
into 16384-token chunks, a last chunk counted if it has >= 4096 tokens (the recorder's swap threshold). That is a first
wave of ~120 large passes, against ~145 on the judge. Per pass, the busiest rank's routes over the mean, summed over
the 60 NVFP4 layers (1..60: layers 0 and 61 are BF16, not on the packed kernel, so never moved), are scored under the
placement in force before the pass. The pass's counts then enter the recorder window. Every --interval large passes
the manager runs sglang.srt.eplb.eplb_algorithms.swap.rebalance_experts on the last --buffer passes (the recorder is
reset after each rebalance, so the window holds the passes since the previous rebalance, at most --buffer), unless the
window's mean balancedness (mean / max rank load per layer, averaged over layers and passes, all 62 layers, as the
recorder computes it) exceeds --threshold.
Per rebalance it reports the slots that change (each one a 28.3 MB packed expert received by its new rank), the layers
that change, and per layer the most slots any one rank receives (layers move one after another, ranks in parallel).
"""
import argparse
import importlib.util
import json

import numpy as np
import torch

E, R = 256, 8
PER = E // R
CHUNK, MIN_TOKENS = 16384, 4096
MOVABLE = slice(1, 61)
EXPERT_BYTES = 28_311_552 + 4 * 4  # packed w13 + w2 + four fp32 scale rows

spec = importlib.util.spec_from_file_location(
    "swap", "/work/serving/wt-next/python/sglang/srt/eplb/eplb_algorithms/swap.py")
swap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(swap)


def chunk_counts(files):
    out = []
    for name in files:
        routes = np.load(f"/work/serving/rig/real/analysis/{name}.npy", mmap_mode="r")
        bounds = np.load(f"/work/serving/rig/real/analysis/{name}.bounds.npy")
        for p in range(len(bounds) - 1):
            for s in range(int(bounds[p]), int(bounds[p + 1]), CHUNK):
                e = min(s + CHUNK, int(bounds[p + 1]))
                if e - s < MIN_TOKENS:
                    continue
                blk = np.asarray(routes[s:e]).astype(np.int64)
                c = np.zeros((blk.shape[1], E), dtype=np.int64)
                for li in range(blk.shape[1]):
                    c[li] = np.bincount(blk[:, li, :].reshape(-1), minlength=E)[:E]
                out.append(c)
    return np.stack(out)


def ratio(counts_pass, rank_of):
    """busiest rank's routes / mean, summed over the movable layers. counts [L, E], rank_of [L, E]"""
    loads = np.zeros((counts_pass.shape[0], R))
    for li in range(counts_pass.shape[0]):
        loads[li] = np.bincount(rank_of[li], weights=counts_pass[li], minlength=R)
    lm = loads[MOVABLE]
    return lm.max(1).sum() / lm.mean(1).sum(), loads


def balancedness(loads):  # recorder's utilization rate of one pass: mean over all layers of mean / max
    return float(np.mean(loads.mean(1) / np.maximum(loads.max(1), 1)))


def run(counts, interval, buffer, threshold, max_rebalances=None):
    L = counts.shape[1]
    p2l = np.tile(np.arange(E), (L, 1))
    rank_of = np.empty((L, E), dtype=np.int64)
    window, bal_window, ratios, events = [], [], [], []
    for t in range(counts.shape[0]):
        for li in range(L):
            rank_of[li, p2l[li]] = np.arange(E) // PER
        r, loads = ratio(counts[t], rank_of)
        ratios.append(r)
        window.append(counts[t])
        bal_window.append(balancedness(loads))
        window = window[-buffer:]
        if (t + 1) % interval:
            continue
        done = sum(1 for e in events if e["moved"])
        mean_bal = float(np.mean(bal_window))
        bal_window = []
        if threshold < 1.0 and mean_bal > threshold or (max_rebalances is not None and done >= max_rebalances):
            events.append(dict(at=t + 1, moved=False, balancedness=mean_bal))
            window = []
            continue
        new_p2l, _, _ = swap.rebalance_experts(
            tokens_per_expert=torch.from_numpy(np.stack(window)), physical_to_logical_map=torch.from_numpy(p2l),
            num_physical_experts=E, num_local_physical_experts=PER)
        new_p2l = new_p2l.numpy()
        new_p2l[[0, L - 1]] = p2l[[0, L - 1]]  # layers 0 and 61 are not moved (not on the packed kernel)
        changed = new_p2l != p2l  # [L, E] slots that receive a new expert
        per_rank = changed.reshape(L, R, PER).sum(2)  # [L, R]
        events.append(dict(at=t + 1, moved=True, balancedness=mean_bal, slots=int(changed.sum()),
                           layers=int(changed.any(1).sum()), max_rank_slots_sum=int(per_rank.max(1).sum()),
                           bytes_total=int(changed.sum()) * EXPERT_BYTES))
        p2l = new_p2l
        window = []
    return np.array(ratios), events


def stall_s(ev, fixed, per_layer, bw):
    if not ev["moved"]:
        return 0.002  # dump + all_reduce + the threshold check
    return fixed + per_layer * ev["layers"] + ev["max_rank_slots_sum"] * EXPERT_BYTES / bw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", default="routes_long_place1,routes_long_gen1")
    ap.add_argument("--pass-s", type=float, default=0.69, help="a large pass at the trivial placement's balance")
    ap.add_argument("--moe-share", type=float, default=0.42, help="share of a pass that scales with busiest / mean")
    ap.add_argument("--out", default="/work/serving/research/b33/eplb_cost_sim.json")
    a = ap.parse_args()
    torch.set_num_threads(4)
    counts = chunk_counts(a.files.split(","))
    print(f"{counts.shape[0]} large passes, {counts.shape[1]} layers")
    policies = [("interval 8, buffer 8 (tonight)", 8, 8, 1.0, None),
                ("interval 16, buffer 16", 16, 16, 1.0, None),
                ("interval 32, buffer 32", 32, 32, 1.0, None),
                ("interval 8, buffer 8, at most 2 rebalances", 8, 8, 1.0, 2),
                ("interval 8, buffer 8, at most 3 rebalances", 8, 8, 1.0, 3),
                ("interval 16, buffer 16, at most 2 rebalances", 16, 16, 1.0, 2),
                ("interval 8, buffer 8, threshold 0.80", 8, 8, 0.80, None),
                ("interval 8, buffer 8, threshold 0.83", 8, 8, 0.83, None),
                ("interval 16, buffer 16, threshold 0.82", 16, 16, 0.82, None),
                ("no rebalancer", 10 ** 9, 8, 1.0, None)]
    base_ratio = None
    results = []
    for name, interval, buffer, thr, cap in policies:
        ratios, events = run(counts, interval, buffer, thr, cap)
        if base_ratio is None and name == "no rebalancer":
            pass
        results.append((name, ratios, events))
    base = [r for n, r, _ in results if n == "no rebalancer"][0]
    b0 = float(base.mean())
    rows = []
    for name, ratios, events in results:
        f = (1 - a.moe_share) + a.moe_share * ratios / b0  # pass time relative to the no-rebalancer mean pass
        compute_s = float(f.sum()) * a.pass_s
        moved = [e for e in events if e["moved"]]
        row = dict(policy=name, mean_ratio=float(ratios.mean()), last_quarter_ratio=float(ratios[-len(ratios) // 4:].mean()),
                   rebalances=len(moved), checks=len(events), compute_s=compute_s,
                   slots=[e["slots"] for e in moved], layers=[e["layers"] for e in moved],
                   max_rank_slots=[e["max_rank_slots_sum"] for e in moved],
                   gb_total=round(sum(e["bytes_total"] for e in moved) / 1e9, 1))
        for tag, fixed, per_layer, bw in (("low", 0.05, 0.002, 300e9), ("mid", 0.08, 0.0035, 180e9),
                                          ("high", 0.12, 0.006, 100e9)):
            row[f"stall_{tag}_s"] = round(sum(stall_s(e, fixed, per_layer, bw) for e in events), 2)
        rows.append(row)
    nb = [r for r in rows if r["policy"] == "no rebalancer"][0]["compute_s"]
    for r in rows:
        print(f"{r['policy']:44s} ratio mean {r['mean_ratio']:.3f} (last quarter {r['last_quarter_ratio']:.3f}) | "
              f"rebalances {r['rebalances']:2d} | compute {100 * (r['compute_s'] / nb - 1):+5.1f}% | stalls "
              f"{r['stall_low_s']:.1f} / {r['stall_mid_s']:.1f} / {r['stall_high_s']:.1f} s | net "
              f"{100 * ((r['compute_s'] + r['stall_low_s']) / nb - 1):+5.1f} / {100 * ((r['compute_s'] + r['stall_mid_s']) / nb - 1):+5.1f}"
              f" / {100 * ((r['compute_s'] + r['stall_high_s']) / nb - 1):+5.1f}% | moved {r['gb_total']} GB")
        print(f"{'':44s} slots per rebalance {r['slots'][:12]} layers {r['layers'][:12]} max-rank slots {r['max_rank_slots'][:12]}")
    json.dump(dict(passes=int(counts.shape[0]), pass_s=a.pass_s, moe_share=a.moe_share, rows=rows), open(a.out, "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
