# Harness-compatible wrapper (kernel_fn(data)) for tierA_lossless.cu: lossless q_len-8 verify attention for Muse Spark
# (16 query heads, 2 KV heads, head dim 64 per GPU; FP8 E4M3 cache, page size 1).
#
# Launch plan (static per (batch, layer type); the kernel splits each request's keys on the device from cache_seqlens):
#   sliding: B = 1: lean8s (16-CTA clusters, 2 per KV head) when 2 * Hkv such clusters co-reside, else attn8;
#            B >= 2: attn8, K = 1, C = the largest of 12, 6, 3 whose B clusters co-reside (H100: 12 for B <= 7,
#            6 for B <= 16 ... 21, else 3)
#   full:    attn8 for B <= 2, attn8w for B >= 3; (K, C) = the most CTAs <= SMs // 8 * 8 with K <= 16 clusters per
#            request of C co-resident CTAs (cudaOccupancyMaxActiveClusters for the kernel), ties to larger clusters;
#            measured override on 132-SM parts (H100 / H200): B = 4 -> attn8w K 7 C 4 (K 16 C 2 was 8 us slower).
# Workspaces (allocate before CUDA-graph capture, zero-initialised, self-resetting): gpart f32 [B * Hkv/2 * K * 128 * 68]
# and counter int32 [B * Hkv/2 * C], used only when K > 1.
import os

import torch
from torch.utils.cpp_extension import load

HERE = os.path.dirname(os.path.abspath(__file__))
ROPE_POSITIONS = 1 << 21
RMS_EPS = 1e-5
_mod = None
_caps = {}
_ws = {}
_rope = {}


def module():
    global _mod
    if _mod is None:
        _mod = load("tierA_lossless", sources=[os.path.join(HERE, "tierA_lossless.cu")],
                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _mod


def _cap(kernel, c):
    if (kernel, c) not in _caps:
        _caps[(kernel, c)] = int(module().max_active_clusters(kernel, c))
    return _caps[(kernel, c)]


def slide_c(batch):
    """Sliding windows: one cluster per (request, head pair), the largest C in (12, 6, 3) whose B clusters all
    co-reside (measured on H100: C 12 beats C 6 by ~2 us for B 3..7, and loses once it needs a second wave)."""
    for c in (12, 6, 3):
        if _cap(0, c) >= batch:
            return c
    return 3


FULL_OVERRIDE = {132: {4: (1, 7, 4)}}   # SM count -> {batch: (kernel, K, C)}, measured (plan_sweep_full.log)


USE_LEAN8S = True


def plan(batch, sliding, device=None, hkv=2):
    """(kernel, K, C): kernel 0 = attn8, 1 = attn8w (grid (C, K * batch * Hkv/2)); 2 = lean8s (grid (16, 2 * Hkv))."""
    if sliding:
        if batch == 1 and USE_LEAN8S and _cap(2, 16) >= 2 * hkv:
            return 2, 1, 16
        return 0, 1, slide_c(batch)
    kernel = 1 if batch >= 3 else 0
    sms = torch.cuda.get_device_properties(device or torch.cuda.current_device()).multi_processor_count
    ov = FULL_OVERRIDE.get(sms, {}).get(batch)
    if ov is not None and _cap(ov[0], ov[2]) >= ov[1] * batch:
        return ov
    per = max(1, (sms // 8 * 8) // batch)
    best = (0, 1, 1)
    for c in (16, 8, 4, 2, 1):
        if c > per:
            continue
        k = min(per // c, _cap(kernel, c) // batch, 16)
        if k >= 1 and k * c > best[0]:
            best = (k * c, k, c)
    return kernel, best[1], best[2]


def workspace(batch, hkv, K, C, device):
    key = (batch, hkv, K, C, str(device))
    if key not in _ws:
        _ws[key] = (torch.zeros(max(1, batch * (hkv // 2) * K * 128 * 68), dtype=torch.float32, device=device),
                    torch.zeros(max(1, batch * (hkv // 2) * C), dtype=torch.int32, device=device))
    return _ws[key]


def cos_sin_cache(theta, device, d=64):
    """[2^21, d] f32 cos | sin, built exactly as SGLang's RotaryEmbedding / the harness baseline build it."""
    key = (theta, str(device))
    if key not in _rope:
        inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float, device=device) / d))
        freqs = torch.einsum("i,j -> ij", torch.arange(ROPE_POSITIONS, dtype=torch.float, device=device), inv_freq)
        _rope[key] = torch.cat((freqs.cos(), freqs.sin()), dim=-1)
    return _rope[key]


def norm_lanes(tokens, heads=18):
    """Lanes per row of the stock Triton QK-norm (its BLOCK_M by row count): 32 for BLOCK_M 4, 16 for BLOCK_M 8.
    heads = Hq + Hkv = 18 when the norm runs without the fused KV store (FA3 backend, harness baseline)."""
    rows = tokens * heads
    assert rows < 8192, "stock BLOCK_M 16+ layout not mirrored"
    return 32 if rows < 1024 else 16


def run(qkv, positions, cos_sin, cache_seqlens, page_table, cache_loc, k_cache, v_cache, k_scale, v_scale, out,
        window, qk_scale, eps=RMS_EPS, lanes=None):
    """Raw entry: qkv bf16 [B*8, 2304]; positions int64 [B*8]; cos_sin f32 [P, 64] (sliding); cache_seqlens int32 [B]
    (cached + 8); page_table int32 [B, W]; cache_loc int64 [B*8]; k/v_cache e4m3 [rows, 128] (written: the 8B new
    rows); k/v_scale f32 []; out bf16 [B*8, 1024] (written)."""
    batch = page_table.shape[0]
    hkv = k_cache.numel() // k_cache.shape[0] // 64
    kernel, K, C = plan(batch, window != 0, qkv.device, hkv)
    gpart, counter = workspace(batch, hkv, K, C, qkv.device)
    module().run(qkv, positions, cos_sin, cache_seqlens, page_table, cache_loc, k_cache, v_cache, k_scale, v_scale,
                 gpart, counter, out, kernel, K, C, window, lanes or norm_lanes(qkv.shape[0]), qk_scale, eps)
    return out


def kernel_fn(data):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    assert length == 8 and d == 64 and hq == 8 * hkv and cfg["page_size"] == 1
    dev = data["qkv"].device
    window = cfg["window"]
    cos_sin = cos_sin_cache(cfg["rope_theta"], dev) if cfg["rope_theta"] else torch.empty(1, device=dev)
    out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=dev)
    run(data["qkv"].view(batch * length, -1), data["positions"], cos_sin, data["cache_seqlens"], data["page_table"],
        data["cache_loc"], data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"],
        out.view(batch * length, -1), window, cfg["sm_scale"] * cfg["qk_scale_factor"])
    return out
