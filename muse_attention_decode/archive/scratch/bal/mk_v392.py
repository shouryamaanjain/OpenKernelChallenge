# sub_v392.py = v382 + G3_BATCHES (1, 16, 32) + attn8b (balanced split-KV verify full) for BAL_BATCHES
import sys
src = open(sys.argv[4] if len(sys.argv) > 4 else "sub_v382.py").read()
kern = open(sys.argv[3] if len(sys.argv) > 3 else "scratch/bal/attn8b.cu").read().replace("  constexpr int L = 8, ROWS = 128, NQ = 128, NKV = 32;\n", "  constexpr int L = 8, ROWS = 128, NQ = 128, NKV = 32;\n  static_assert(QS >= 9 && QPD <= 7, \"segment B staging uses ring slots 7, 8\");\n", 1)
out = sys.argv[1] if len(sys.argv) > 1 else "sub_v392.py"
mod = sys.argv[2] if len(sys.argv) > 2 else "muse_attn_v392"


def rep(a, b, cnt=1):
    global src
    n = src.count(a)
    assert n == cnt, (n, a[:100])
    src = src.replace(a, b)


import re as _re
src = _re.sub(r'load_inline\("muse_attn_v3\d\d"', f'load_inline("{mod}"', src, count=1)
# the kernel right after attn8q
anchor = "// ---------------------------------------------------------------- q_len 8, one KV head per CTA\n// For sliding windows"
rep(anchor, kern + "\n\n" + anchor)
# host: balanced launch before the attn8q/attn8v branches
rep("""  if (L == 8) {
    // long full-attention ranges: alternating consumers (both heads each); otherwise one head per consumer
    const bool wide = window == 0 && chunk >= 32 * TILE;""",
"""  if (L == 8 && window == 0 && (pt_prefetch & 134217728)) {   // balanced split-KV: grid (1, K) without clusters, C = 1
    const size_t smemb = QS * QSLOT + 4 * VT_BYTES + 2 * QS * TILE * 4 + QPL * 2 * 64 * 64 + 8 * 64 * 4 + 8 * 256 + (2 * QS + 2) * 8 + 64 + 128
                         + 128 * 128 + 32 * 128 + QPL * 2 * 64 * 64 + 8 * 256 + 128;
    cfg.gridDim = dim3(1, K, 1);
    cfg.blockDim = dim3(NTQ, 1, 1);
    cfg.dynamicSmemBytes = smemb;
    at[0].val.clusterDim.x = 1;
    p.pt_prefetch = 0;
    auto kb = (pt_prefetch & 131072) ? attn8b_kernel<112> : attn8b_kernel<104>;
    cudaFuncSetAttribute(kb, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemb);
    cudaLaunchKernelEx(&cfg, kb, p, (int)chunk);
    return;
  }
  if (L == 8) {
    // long full-attention ranges: alternating consumers (both heads each); otherwise one head per consumer
    const bool wide = window == 0 && chunk >= 32 * TILE;""")
# python knobs
src = src.replace("G3_BATCHES = (1, 16)\n", "G3_BATCHES = (1, 16, 32)\n"); rep("G3_BATCHES = (1, 16, 32)\n", "G3_BATCHES = (1, 16, 32)\nBAL_BATCHES = (16, 32)   # q_len 8 full attention: balanced split-KV (attn8b) for these batch sizes\nBAL_CTAS = 0             # CTAs of the balanced grid (0: one per SM)\n")
rep("""    else:
        K, C = _split(batch, length, cfg, max_pages, ngrp)
    key = (batch, length, hq, hkv, K, C, cfg["rope_theta"], cfg["window"], dev)
    if key not in _bufs:
        gpart = torch.zeros(max(1, batch * ngrp * K * length * 16 * 68 if K > 1 else 1), dtype=torch.float32, device=dev)""",
"""    else:
        K, C = _split(batch, length, cfg, max_pages, ngrp)
    bal = (length == 8 and not cfg["window"] and batch in BAL_BATCHES and batch <= 32 and ngrp == 1 and not cfg["rope_theta"]
           and ATTN8Q)
    if bal:
        K, C = (BAL_CTAS or torch.cuda.get_device_properties(dev).multi_processor_count), 1
    key = (batch, length, hq, hkv, K, C, cfg["rope_theta"], cfg["window"], dev)
    if key not in _bufs:
        gpart = torch.zeros(max(1, batch * ngrp * (1 if bal else K) * length * 16 * 68 if K > 1 else 1), dtype=torch.float32, device=dev)""")
rep("""                  | (4194304 if oneh else 0),""",
"""                  | (4194304 if oneh else 0)
                  | ((134217728 | (131072 if Q_CREG == 112 else 0)) if bal else 0),""")
open(out, "w").write(src)
print("wrote", out, len(src))
