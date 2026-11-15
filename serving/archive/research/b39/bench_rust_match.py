"""Batch 39: time the Rust TreeCore's insert / match_prefix on an 80K-token key, CPU only, using the judge image's own
compiled binding (/sgl-workspace/sglang/python: the base tree core, which our patches do not touch).
FULL component only, device "cpu", page size 1, no HiCache: the per-request host cost of the key walk and of passing
the key across the boundary (an int64 array buffer, adapter.py:95-100).
Run: docker exec -e CUDA_VISIBLE_DEVICES= okc-serve nice -n 19 /opt/sglang/bin/python -I \
         /work/serving/research/b39/bench_rust_match.py
"""
import random
import statistics
import sys
import time
from array import array

sys.path.insert(0, "/sgl-workspace/sglang/python")

import torch  # noqa: E402

from sglang.srt.mem_cache.rust_tree_core import mem_cache as m  # noqa: E402


def best(fn, n=21):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return min(ts) * 1e3, statistics.median(ts) * 1e3


def main():
    binding = m.RustUnifiedTreeCoreBinding(
        m.TreeCoreInitParamsBinding(
            eviction_policy="lru", slru_protected_threshold=2, tlru_tail_budget=0, tlru_float_config=None,
            page_size=1, is_write_back=False, enable_hicache=False, write_through_threshold=256, device="cpu",
            swa_sliding_window_size=None, swa_req_ring=False, enable_kv_cache_events=False,
            dynamo_kv_event_format=False, mamba_cache_chunk_size=None, mamba_max_states_per_path=None,
        ),
        [0],
    )
    rng = random.Random(0)
    ctx = [rng.randrange(0, 200_000) for _ in range(75_000)]
    key = array("q", ctx)
    t0 = time.perf_counter()
    step = binding.begin_insert(m.InsertParamsBinding(
        key=key, value=torch.arange(len(ctx), dtype=torch.int64), extra_key=None, cache_salt=None, session_id=None,
        mamba_value=None, prev_prefix_len=0, swa_evicted_seqlen=0, swa_branching_seqlen=0, inserted_len=0,
        priority=0, track_adopted_ranges=False, rotation_base=None))
    while step.result is None:
        step = binding.resume_insert()
    print(f"insert 75,000 tokens: {1e3 * (time.perf_counter() - t0):.3f} ms (first insert, includes node creation)")
    for n_new in (753, 5_000):
        q = array("q", ctx + [rng.randrange(0, 200_000) for _ in range(n_new)])
        params = m.MatchParamsBinding(key=q, extra_key=None, cache_salt=None)
        b, med = best(lambda: binding.match_prefix(params))
        r = binding.match_prefix(params)
        print(f"match_prefix, key {len(q):,} tokens ({n_new} new): best {b:.3f} ms, median {med:.3f} ms; "
              f"result type {type(r).__name__}")
        b2, med2 = best(lambda: m.MatchParamsBinding(key=array("q", q), extra_key=None, cache_salt=None))
        print(f"  building the params incl. an array copy of the key: best {b2:.3f} ms")


if __name__ == "__main__":
    main()
