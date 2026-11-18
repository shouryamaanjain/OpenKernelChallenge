"""Cross-check: for each judged build, the pre-pool memory outside the target's 'weight'
bucket, X = pre_load*frac - weight - mm_reserve - (target KV + draft KV).
If 'weight' holds every patch-specific load-time item, X is the same for every build."""
GiB = 1 << 30
DRAFT_B_PER_TOKEN = 2 * 3.60 * GiB / 3021734   # Nov 18 log: K 3.60 GB + V 3.60 GB at 3,021,734 tokens
MM_RESERVE = 0.10                               # "Reserving 0.10 GB of the KV budget" (stock log)
# job: (label, frac, pre_load GiB = min 'Load weight begin' over ranks, weight, kvcache, tokens, startup_available, graphs p/v/d)
builds = {
    "fe6bf0cd": ("E  (SP, Marlin)",          0.73, 137.99, 69.879, 19.601, 3589978, 32.957, (2.914, 0.250, 0.074)),
    "724b81b5": ("M  (expert kernel)",       0.73, 137.96, 70.297, 19.680, 3604554, 32.559, (3.143, 0.336, 0.080)),
    "b1e617ef": ("S2 (lending, 32-row tbl)", 0.73, 137.96, 71.145, 19.093, 3497102, 33.438, (2.445, 0.201, 0.072)),
    "c9a1ca70": ("V9 (eager, warm-ups)",     0.73, 137.27, 72.443, 17.771, 3254905, 31.901, (2.520, 0.203, 0.141)),
    "aa2ca788": ("V9",                       0.73, 137.27, 72.443, 17.769, 3254541, 31.067, (3.217, 0.332, 0.146)),
    "20b00bdf": ("PL5 (2x2x128 MiB outbox)", 0.73, 137.30, 72.941, 17.443, 3194782, 31.086, (3.219, 0.330, 0.146)),
    "04114142": ("PL9q1 (2x2x320 MiB)",      0.72, 137.30, 73.004, 16.498, 3021734, 32.451, (3.219, 0.330, 0.146)),
    "0bfb9276": ("PL9q1",                    0.72, 137.30, 73.004, 16.500, 3022092, 33.285, (2.521, 0.201, 0.145)),
    "e4fc66f2": ("U  (o_proj replicated)",   0.78, 137.96, 82.346, 16.065, 2942360, 25.828, (3.141, 0.338, 0.078)),
}
print(f"{'job':9} {'build':26} {'X GiB':>6} {'KV B/tok':>8} {'postpool':>8} {'graphs':>6} {'nongraph':>8}")
for job, (label, frac, pre, w, kv, tok, sa, g) in builds.items():
    draft = tok * DRAFT_B_PER_TOKEN / GiB
    x = pre * frac - w - MM_RESERVE - kv - draft
    per_tok = (kv * GiB + tok * DRAFT_B_PER_TOKEN) / tok
    post = pre * (1 - frac) - sa          # memory taken after the pool, before serving
    print(f"{job:9} {label:26} {x:6.2f} {per_tok:8.0f} {post:8.2f} {sum(g):6.2f} {post - sum(g):8.2f}")
