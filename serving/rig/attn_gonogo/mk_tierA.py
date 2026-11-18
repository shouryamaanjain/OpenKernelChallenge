# Derive the "tier A" variants from the kernel-track final entry (final.py = okc-history/.../final/submission.py):
#   * build with -DLLX=0: PX() = ex2(fmaf(S, cs, OFFSET - m)) (MUFU exponent, FA3's formula) instead of the
#     interpolated-exponent bit trick; only attn8 / attn8w / attn8v / attn8h use PX.
#   * -DFORCE_A8=1: the host run() skips the attn8ys / attn8g3 / attn8g / attn8h / attn8q / BALQ / attn8v branches for
#     q_len 8, so every verify shape ends at `wide ? attn8w_kernel : attn8_kernel<false>` (wide = full layer and a
#     chunk of >= 32 tiles per CTA).
#   * Python dispatch: q_len 8 -> (K, C) from _split (both KV heads per CTA, grid (C, K*B)), pt_prefetch = 0;
#     batch-1 sliding keeps lean8s<67> as is (TIERA_LEAN8S = True) or is forced to attn8 too (tierA_a8.py).
# Usage: python mk_tierA.py  (writes tierA.py and tierA_a8.py next to this file)
import os

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "final.py")).read()


def rep(s, old, new, count=1):
    n = s.count(old)
    assert n == count, (old[:80], n)
    return s.replace(old, new)


# ---- CUDA host: a compile-time switch that removes the specialised q_len-8 branches
src = rep(src, "void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc,\n"
               "         torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,\n"
               "         torch::Tensor inv_freq, torch::Tensor gpart, torch::Tensor counter, torch::Tensor out,\n"
               "         int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t page_shift, int64_t window, int64_t rope,\n"
               "         int64_t K, int64_t C, int64_t chunk, int64_t pt_prefetch, double qk_scale) {",
          "#ifndef FORCE_A8\n#define FORCE_A8 0\n#endif\n"
          "void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc,\n"
          "         torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,\n"
          "         torch::Tensor inv_freq, torch::Tensor gpart, torch::Tensor counter, torch::Tensor out,\n"
          "         int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t page_shift, int64_t window, int64_t rope,\n"
          "         int64_t K, int64_t C, int64_t chunk, int64_t pt_prefetch, double qk_scale) {")
src = rep(src, "  if (((pt_prefetch >> 48) & 1) && L == 8 && window != 0 && K == 1",
          "  if (!FORCE_A8 && ((pt_prefetch >> 48) & 1) && L == 8 && window != 0 && K == 1")
src = rep(src, "  if (L == 8 && (window != 0 || (pt_prefetch & 32)) && (pt_prefetch & 2097152)) {",
          "  if (!FORCE_A8 && L == 8 && (window != 0 || (pt_prefetch & 32)) && (pt_prefetch & 2097152)) {")
src = rep(src, "  if (L == 8 && (window != 0 || (pt_prefetch & 32))) {",
          "  if (!FORCE_A8 && L == 8 && (window != 0 || (pt_prefetch & 32))) {")
src = rep(src, "    if (wide && (pt_prefetch & 65536)) {", "    if (!FORCE_A8 && wide && (pt_prefetch & 65536)) {")
src = rep(src, "    if (wide && (pt_prefetch & 32768)) {", "    if (!FORCE_A8 && wide && (pt_prefetch & 32768)) {")

# ---- build: own module name, lossless exponent, forced dispatch
src = rep(src, 'load_inline("muse_attn_v6r02" + ("_pq" if PQ_BUILD else "")',
          'load_inline("muse_attn_tierA_llx0" + ("_pq" if PQ_BUILD else "")')
src = rep(src, '["-O3", "-gencode=arch=compute_90a,code=sm_90a"]',
          '["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DLLX=0", "-DFORCE_A8=1"]')

# ---- Python dispatch: every q_len-8 shape on attn8 / attn8w (lean8s for batch-1 sliding when TIERA_LEAN8S)
tier_fn = '''
TIERA_LEAN8S = True     # batch-1 sliding verify: lean8s<67> as is (True) or attn8 (False)
TIERA_LOG = {}          # (batch, window) -> (K, C, chunk, kernel) for the report
TIERA_SLIDE_PLAN = True  # sliding: K = 1, C by batch (sweep.py, H100, layout b) instead of _split (K up to 8 with C 2)


def _tierA_slide_c(batch):
    return 12 if batch <= 4 else (6 if batch <= 16 else 3)


def _tierA_run(data, cfg, batch, length, hq, hkv, d, page, qkv, dev, max_pages):
    ngrp = hkv // 2
    if cfg["window"] and TIERA_SLIDE_PLAN and SPLIT is None:
        K, C = 1, _tierA_slide_c(batch)
    else:
        K, C = _split(batch, length, cfg, max_pages, ngrp)
    key = ("tierA", batch, length, hq, hkv, K, C, cfg["rope_theta"], cfg["window"], dev)
    if key not in _bufs:
        gpart = torch.zeros(max(1, batch * ngrp * K * length * 16 * 68 if K > 1 else 1), dtype=torch.float32, device=dev)
        counter = torch.zeros(2 * batch * hkv * C + 16 * batch + 64, dtype=torch.int32, device=dev)
        theta = cfg["rope_theta"] or 1.0
        inv_freq = (1.0 / (theta ** (torch.arange(0, d, 2, device=dev).float() / d))).contiguous()
        _bufs[key] = (gpart, counter, inv_freq)
    gpart, counter, inv_freq = _bufs[key]
    out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=dev)
    chunk = -(-max_pages * page // (K * C)) if not cfg["window"] else 0
    TIERA_LOG[(batch, cfg["window"])] = (K, C, chunk, "attn8w" if (not cfg["window"] and chunk >= 32 * 64) else "attn8")
    _module().run(qkv, data["seq_lens"], data["page_table"], data["cache_loc"], data["k_cache"], data["v_cache"],
                  data["k_scale"], data["v_scale"], inv_freq, gpart, counter, out, batch, length, hq, hkv,
                  page.bit_length() - 1, cfg["window"], 1 if cfg["rope_theta"] else 0, K, C, chunk, 0,
                  cfg["sm_scale"] * cfg["qk_scale_factor"])
    return out


def kernel_fn(data: Inputs) -> torch.Tensor:'''
src = rep(src, "\ndef kernel_fn(data: Inputs) -> torch.Tensor:", tier_fn)
src = rep(src, '''    if (LEAN_V1S and length == 8 and cfg["window"] == 2048 and batch == 1 and page == 1 and hkv == 2 and hq == 16
            and cfg["rope_theta"] and caps1.get(16, 0) >= 4):''',
          '''    lean_ok = (LEAN_V1S and length == 8 and cfg["window"] == 2048 and batch == 1 and page == 1 and hkv == 2 and hq == 16
               and cfg["rope_theta"] and caps1.get(16, 0) >= 4)
    if length == 8 and not (TIERA_LEAN8S and lean_ok):
        return _tierA_run(data, cfg, batch, length, hq, hkv, d, page, qkv, dev, max_pages)
    if lean_ok:''')

open(os.path.join(HERE, "tierA.py"), "w").write(src)
open(os.path.join(HERE, "tierA_a8.py"), "w").write(rep(src, "TIERA_LEAN8S = True ", "TIERA_LEAN8S = False"))
print("wrote tierA.py, tierA_a8.py")
