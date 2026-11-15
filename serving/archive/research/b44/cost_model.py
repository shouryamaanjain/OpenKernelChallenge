"""Batch 44 job 2: per-layer cost model of per-pass expert lending (CPU arithmetic, no measurements of the new path).

    python3 -I cost_model.py

Inputs (labels: M = measured on the rig / judge, E = estimate):
  NS_ROUTE   205 ns per route on the busiest rank (M, coordinator: route-row kernel at ~22K routes, H100)
  RATIOS     busiest / mean before and after lending, per pass size, from plan/plan_study.log (M on recorded
             routing): exact rule, S = 1 / S = 2, borrower fixed cost charged in the plan as T // 10 routes
  BORROW_FIX borrowed call's fixed cost with today's kernel: 0.20 ms at 16,384 tokens for a call with (almost) no
             local route (M: layout + zeros for every token, rig/RESEARCH_LOG.md Nov 14 18:15), + 0.10 ms for adding
             the two [T, 4096] bf16 outputs (E: 384 MiB at ~3.5 TB/s); both scale with T. Already inside RATIOS via
             the T // 10 penalty, so not subtracted again.
  OVERHEAD   counts per (expert, eighth) + plan kernel + index-select of the lent expert (28.3 MB copy): 30 us (E)
  TRANSFER   all-gather of S x 8 x 28.3 MB: 0.59 ms for S = 1 (research/b38/nccl.md: 256 MiB in 0.671 ms), what it
             costs the critical path depends on whether it overlaps the main expert call:
               A serialized: the persistent expert kernel (132 CTAs, large shared memory) leaves NCCL no SM until
                 its call ends, so the borrowed call waits the whole all-gather (cost = its time)
               B contended: NCCL's blocks get some SMs and the expert launches running meanwhile slow x1.5
                 (the qkv GEMM's measured x1.2-1.85 under held blocks, rig/RESEARCH_LOG.md Nov 15) for the
                 all-gather's duration (cost = 0.5 x its time)
               C overlapped: a copy-engine (zero-SM) transfer, or the expert kernel launched on 116 of 132 SMs while
                 the transfer runs (cost = 12% of the expert work during the transfer, about 0.12 x its time)
"""
NS_ROUTE = 205e-6  # ms
RATIOS = {  # T: (before, S=1 after, S=2 after)
    16384: (1.526, 1.212, 1.094),
    8624: (1.541, 1.213, 1.094),
    4096: (1.562, 1.221, 1.097),
}
OVERHEAD = 0.030
AG_MS = {1: 0.59, 2: 1.18}
SCEN = {"A serialized": 1.0, "B contended": 0.5, "C overlapped": 0.12}
LAYERS = 60


def net_ms(T, S, scen):
    before, a1, a2 = RATIOS[T]
    after = a1 if S == 1 else a2
    gain = (before - after) * T * NS_ROUTE
    return gain - OVERHEAD - SCEN[scen] * AG_MS[S], gain


def breakeven(S, scen):
    before, a1, a2 = RATIOS[16384]
    per_token = (before - (a1 if S == 1 else a2)) * NS_ROUTE
    return (OVERHEAD + SCEN[scen] * AG_MS[S]) / per_token


def main():
    print("per layer (ms) and per chunk (60 layers, ms); gain = route work removed from the busiest rank")
    print(f"{'T':>6s} {'S':>2s} {'gain':>6s} | " + " | ".join(f"{s:>22s}" for s in SCEN))
    for T in RATIOS:
        for S in (1, 2):
            cells = []
            for scen in SCEN:
                net, gain = net_ms(T, S, scen)
                cells.append(f"{net:+6.2f} /layer {net * LAYERS:+6.0f} /chunk")
            print(f"{T:6d} {S:2d} {gain:6.2f} | " + " | ".join(cells))
    print("break-even rows (lending off below):")
    for S in (1, 2):
        print("  S=%d: " % S + ", ".join(f"{scen} {breakeven(S, scen):,.0f}" for scen in SCEN))


if __name__ == "__main__":
    main()
