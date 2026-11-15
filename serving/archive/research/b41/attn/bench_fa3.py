"""Batch 41 job 2: FA3 FP8 prefill attention alone, at one rank's Muse shapes, on the H100 (rig; no server needed).

    docker exec okc-serve bash -c 'cd /tmp && python /work/serving/research/b41/attn/bench_fa3.py [--quick]'

Shapes: 16 q heads over 2 KV heads, head dim 64, e4m3 Q/K/V with per-(batch, kv head) descales (as
FlashAttentionBackend.forward_extend passes them), causal full layers and sliding layers (window (2047, 0)).
Calls sgl_kernel.flash_attn exactly as the backend's prefill path does (flash_attn_with_kvcache, page_size 1,
num_splits 0 = FA3 heuristic, pack_gqa default). Measures, per case:
  paged:      page table = consecutive slots (a fresh prompt's allocation)
  paged-shuf: page table = random permutation of slots (worst-case scatter)
  varlen:     flash_attn_varlen_func on contiguous K/V (no page table, TMA loads) -- what a non-paged call would get
  margin16:   paged with sm_margin=16 (what leaving SMs to a concurrent collective costs)
  parts4:     the 16,384-row chunk as 4 calls of 4,096 rows (prefix grows), the per-part call pattern
and prints TFLOPS = 4 * 64 * 16 * attended pairs / time, plus bit-identity of varlen and parts4 against paged.
"""
import argparse
import fcntl

import torch
from sgl_kernel.flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache

HQ, HK, D, WINDOW = 16, 2, 64, 2048
FP8 = torch.float8_e4m3fn


def pairs(rows, prefix, window=None):
    k = prefix + torch.arange(1, rows + 1, dtype=torch.int64)
    return int((k.clamp(max=window) if window else k).sum())


def timed(fn, reps):
    fn()
    torch.cuda.synchronize()
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    best = float("inf")
    for _ in range(3):
        start.record()
        for _ in range(reps):
            fn()
        stop.record()
        stop.synchronize()
        best = min(best, start.elapsed_time(stop) / reps)
    return best  # ms


def run_case(label, rows, prefix, reqs, sliding, reps, quick):
    dev = "cuda"
    ctx = prefix + rows
    g = torch.Generator(device=dev).manual_seed(0)
    q = (torch.randn(reqs * rows, HQ, D, device=dev, generator=g) * 0.5).to(FP8)
    # one cache region per request, consecutive slots
    k_all = (torch.randn(reqs * ctx, 1, HK, D, device=dev, generator=g) * 0.5).to(FP8)
    v_all = (torch.randn(reqs * ctx, 1, HK, D, device=dev, generator=g) * 0.5).to(FP8)
    table = torch.arange(reqs * ctx, device=dev, dtype=torch.int32).view(reqs, ctx)
    shuf = torch.randperm(reqs * ctx, device=dev).to(torch.int32).view(reqs, ctx)
    cache_seqlens = torch.full((reqs,), ctx, device=dev, dtype=torch.int32)
    cu_q = torch.arange(0, (reqs + 1) * rows, rows, device=dev, dtype=torch.int32)
    descale = torch.ones(reqs, HK, device=dev, dtype=torch.float32)
    window = (WINDOW - 1, 0) if sliding else (-1, -1)
    scale = D**-0.5

    def paged(pt=table, margin=0, qq=q, seqlens=cache_seqlens, cuq=cu_q, mq=rows):
        return flash_attn_with_kvcache(q=qq, k_cache=k_all, v_cache=v_all, page_table=pt, cache_seqlens=seqlens,
                                       cu_seqlens_q=cuq, max_seqlen_q=mq, softmax_scale=scale, causal=True,
                                       window_size=window, k_descale=descale, v_descale=descale, sm_margin=margin,
                                       ver=3)

    k_flat, v_flat = k_all.view(-1, HK, D), v_all.view(-1, HK, D)
    cu_k = torch.arange(0, (reqs + 1) * ctx, ctx, device=dev, dtype=torch.int32)

    def varlen():
        return flash_attn_varlen_func(q, k_flat, v_flat, cu_q, cu_k, max_seqlen_q=rows, max_seqlen_k=ctx,
                                      softmax_scale=scale, causal=True, window_size=window, q_descale=None,
                                      k_descale=descale, v_descale=descale, num_splits=0)

    flop = 4 * D * HQ * pairs(rows, prefix, WINDOW if sliding else None) * reqs
    kind = "sliding" if sliding else "full"
    ref = paged()
    out = {"paged": timed(paged, reps)}
    if not quick:
        out["paged-shuf"] = timed(lambda: paged(pt=shuf), reps)
        out["margin16"] = timed(lambda: paged(margin=16), reps)
    same = {}
    try:
        out["varlen"] = timed(varlen, reps)
        same["varlen"] = torch.equal(varlen(), ref)
    except Exception as e:  # noqa: BLE001
        same["varlen"] = f"failed: {type(e).__name__}: {str(e)[:80]}"
    if reqs == 1 and rows % 4 == 0 and rows >= 4096:
        part = rows // 4
        part_seqlens = [torch.full((1,), prefix + (p + 1) * part, device=dev, dtype=torch.int32) for p in range(4)]
        part_cu_q = torch.tensor([0, part], device=dev, dtype=torch.int32)

        def parts():
            return [paged(qq=q[p * part:(p + 1) * part], seqlens=part_seqlens[p], cuq=part_cu_q, mq=part)
                    for p in range(4)]

        out["parts4"] = timed(parts, reps)
        same["parts4"] = torch.equal(torch.cat(parts()), ref)
    cols = "  ".join(f"{k} {v * 1e3:8.1f} us {flop / (v * 1e-3) / 1e12:6.1f} TF" for k, v in out.items())
    print(f"{label:34s} {kind:7s} {flop / 1e12:7.3f} TFLOP | {cols} | bit-identical to paged: {same}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    lock = open("/work/.gpu.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    print(f"device {torch.cuda.get_device_name()}, torch {torch.__version__}")
    cases = [
        ("16384 rows, prefix 0", 16384, 0, 1),
        ("16384 rows, context 37K", 16384, 20616, 1),
        ("16384 rows, context 74K", 16384, 57776, 1),
        ("753 rows, context 80K", 753, 79247, 1),
        ("8 x 753 rows, context 80K", 753, 79247, 8),
    ]
    for label, rows, prefix, reqs in cases:
        for sliding in (False, True):
            run_case(label, rows, prefix, reqs, sliding, args.reps, args.quick)


if __name__ == "__main__":
    main()
