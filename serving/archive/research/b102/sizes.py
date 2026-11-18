"""Exact byte counts of the candidate's static buffers (snap-PL9q9, layout D flags)."""
GiB = 1 << 30
H = 8192          # hidden
EH = 4096         # kernel HIDDEN_SIZE (expert width)
TOP_K, NLOC = 8, 32
# --- expert kernel scratch: kernels/ops/moe/muse_spark_nvfp4_experts.py:30-50, 82-110
def scratch(max_rows_per_launch, max_tokens_per_launch=1024):
    pairs = max_tokens_per_launch * TOP_K
    srows = max(pairs, max_rows_per_launch)
    pad = 16 * ((srows + NLOC * (128 - 1)) // 128) - NLOC
    tile = (srows + pad) * 2 * EH
    rows = 2 * (srows + 1)
    inter = rows * EH * 2
    parts = dict(inter=inter, zbuf=inter, token_tiles=tile, inter_tiles=tile,
                 prev_routes=2 * srows, ctrl=1024 * 4, no_replicas=(1 + 8 * 4) * 4)
    return parts, sum(parts.values())
for m in (20480, 16384, 10240, 8192):
    p, t = scratch(m)
    print(f"expert scratch MAXM={m:6}: {t:>13,} B = {t/GiB:.3f} GiB  ({ {k: round(v/2**20,1) for k,v in p.items()} } MiB)")
# --- packed tables vs Marlin (same bytes): pack_muse_spark_nvfp4_experts
w13 = NLOC * 512 * 32 * 1152; w2 = NLOC * 256 * 32 * 1152
marlin13 = NLOC * (2 * EH) * (EH // 2) + NLOC * (2 * EH) * (EH // 16)
marlin2 = NLOC * EH * (EH // 2) + NLOC * EH * (EH // 16)
print(f"packed w13+w2 per layer {w13+w2:,} B vs Marlin codes+scales {marlin13+marlin2:,} B; x60 NVFP4 layers = {60*(w13+w2)/GiB:.2f} GiB")
# --- lending scratch: srt/layers/muse_spark/muse_spark_expert_lending.py:131-143 (rows = MAX_BORROWED_EXPERTS = 2)
row = (w13 + w2) // NLOC
for r in (2, 32):
    print(f"lending scratch {r:2} rows: {r*row + 2*NLOC*4:,} B = {(r*row)/GiB:.3f} GiB  (one row = {row:,} B)")
# --- pull outboxes: muse_spark.py:2138-2150, layernorm_sp.py:224-246, layernorm_sp_pipeline.py:152-175
def outboxes(chunk, part, slots=2, max_parts=8, min_part=4096):
    p = part * -(-chunk // (part * max_parts))
    parts, prow = -(-chunk // p), p + min_part
    cap = 2 * prow * H
    return parts, prow, cap, parts * slots * cap
for chunk, part in ((32768, 16384), (49152, 16384), (49152, 24576), (32768, 10928), (49152, 8192)):
    n, prow, cap, tot = outboxes(chunk, part)
    print(f"outboxes chunk {chunk} part {part}: {n} parts x 2 slots x {cap:,} B (rows {prow}) = {tot:,} B = {tot/GiB:.3f} GiB")
    n, prow, cap, tot1 = outboxes(chunk, part, slots=1)
    print(f"   (one slot: {tot1/GiB:.3f} GiB; tail rows {prow} vs part {part}: tail share {(prow-part)/prow:.2f})")
# --- timed exchange at load: layernorm_sp.py:208-220 (payload + 8x received, freed + empty_cache)
cap = outboxes(49152, 16384)[2]
print(f"timed exchange transient: {cap*9:,} B = {cap*9/GiB:.2f} GiB (freed, empty_cache at layernorm_sp.py:271)")
# --- warm_up_collectives transient: layernorm_sp.py:499-517
e = 2048 * 8192
print(f"warm-up transient: shard {e*2/2**20:.0f} MiB + gathered {e*2*8/2**20:.0f} MiB (freed)")
# --- drafter multimem gatherer: dflash.py:793-795, triton_symm_mem_ag.py:427-444, 334-336
for chunk in (16384, 32768, 49152):
    print(f"drafter fc multimem buffer at chunk {chunk}: {chunk*H*2:,} B = {chunk*H*2/GiB:.2f} GiB")
# --- verify attention workspace: kernels/ops/attention/muse_spark_verify_attention.py:188-198
print(f"verify-attention workspace: {132*128*68*4 + 132*4:,} B")
# --- KV token cost
kv = 8421
print(f"KV: {kv} B/token/rank -> 1 GiB = {GiB/kv:,.0f} tokens; replica row 1.70 GB = {1.70e9/kv:,.0f} tokens")
