#!/usr/bin/env python3
"""CPU replay of the 18:05 rig stall with the stock tree (Rust core), SWA allocator and SWAPrefillBudget.

Emulates the radix-tree inserts of aab3 (prompt 1 = t00204/004 in two chunks + three finished runs), then admits
prompt 2 (t00222/009) exactly as PrefillAdder.add_one_req does: match, temporary lock of req.last_node, then
memory_budget.check_prefill (schedule_policy.py:1431-1437 -> 1617 -> prefill_budget.py:230-269).
Also replays aab2's admitted cases as controls.  Run (CPU only):
  docker exec -e CUDA_VISIBLE_DEVICES= -w /tmp okc-serve python3 /work/serving/research/b127/hang-risk/replay_stall.py
"""
import json
import struct
import sys
from array import array

import numpy as np
import torch

from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler

REC = "/nvme/records/fresh1"
SWA = ComponentType.SWA


def load(conv_turn, key):
    with open(f"{REC}/{conv_turn}/record.safetensors", "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
        m = h[key]
        a, b = m["data_offsets"]
        f.seek(8 + n + a)
        dt = {"I64": np.int64, "I32": np.int32}[m["dtype"]]
        return np.frombuffer(f.read(b - a), dtype=dt).tolist()


def runs(path, turn):
    out = []
    for line in open(path):
        r = json.loads(line)
        if r["turn"] == turn:
            out.append(r["output_ids"])
    return out


def build(full, swa, window):
    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy", page_size=1))
    rtp = ReqToTokenPool(size=8, max_context_len=131072, device="cpu", enable_memory_saver=False)
    kv = SWAKVPool(size=full, size_swa=swa, page_size=1, dtype=torch.bfloat16, head_num=1, head_dim=8,
                   swa_attention_layer_ids=[0], full_attention_layer_ids=[1], device="cpu")
    alloc = SWATokenToKVPoolAllocator(size=full, size_swa=swa, page_size=1, dtype=torch.bfloat16, device="cpu",
                                      kvcache=kv, need_sort=False)
    params = CacheInitParams(req_to_token_pool=rtp, token_to_kv_pool_allocator=alloc, page_size=1, disable=False,
                             sliding_window_size=window, tree_components=(ComponentType.FULL, SWA))
    cache = UnifiedRadixCache(params=params)
    return cache, alloc


def ins(cache, alloc, ids, value, protected):
    """cache_finished/unfinished_req analogue: insert, free this request's duplicate slots."""
    # checkpoint_into_tree (unified_radix_cache.py:1183): prev_prefix_len = cache_protected_len; the tree
    # frees this request's duplicate slots in [prev_prefix_len, prefix_len) itself.
    res = cache.insert(InsertParams(key=RadixKey(array("q", ids)), value=value, prev_prefix_len=protected,
                                    inserted_len=protected, component_evicted_seqlens={SWA: 0}))
    return res


def A(cache, alloc, n):
    from sglang.srt.mem_cache.common import evict_from_tree_cache
    evict_from_tree_cache(cache, n)
    v = alloc.alloc(n)
    assert v is not None, f"alloc {n} failed"
    return v


def matched_indices(cache, ids):
    m = cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", ids))))
    return m


def state(tag, cache, alloc):
    print(f"  [{tag}] full avail {alloc.full_available_size()} evictable {cache.full_evictable_size()} | "
          f"swa avail {alloc.swa_available_size()} evictable {cache.swa_evictable_size()}")


def serve_prompt(cache, alloc, prompt, outs, chunk):
    """One prompt served len(outs) times (first run prefills in chunks; later runs hit the cache)."""
    for k, out in enumerate(outs):
        m = matched_indices(cache, prompt)
        P = m.device_prefix_len
        prefix_idx = (cache.path_device_indices(m.last_device_node)[:P] if P
                      else torch.empty(0, dtype=torch.int64))
        L = len(prompt)
        if k == 0 and L - P > chunk:
            # chunks of `chunk` tokens, each followed by cache_unfinished_req (insert + lock moves to the new leaf)
            value = prefix_idx.to(torch.int64)
            pos = P
            lk = cache.lock(m.last_device_node)
            while L - pos > chunk:
                v = A(cache, alloc, chunk)
                value = torch.cat([value, v])
                ins(cache, alloc, prompt[:pos + chunk], value, pos)
                cache.unlock(lk)
                lk = cache.lock(matched_indices(cache, prompt[:pos + chunk]).last_device_node)
                value = cache.path_device_indices(matched_indices(cache, prompt[:pos + chunk]).last_device_node)
                pos += chunk
            rest = A(cache, alloc, L - pos + len(out) - 1)
            cache.unlock(lk)
            value = torch.cat([value[:pos], rest])
            protected = pos
        else:
            if P == L:
                P = L - 1
                prefix_idx = prefix_idx[:P]
            lk = cache.lock(m.last_device_node)
            new = A(cache, alloc, L - P + len(out) - 1)
            cache.unlock(lk)
            value = torch.cat([prefix_idx.to(torch.int64), new])
            protected = P
        ids = prompt + out[:-1]
        ins(cache, alloc, ids, value, protected)
        print(f"   run {k}: matched {P}/{L}")


def admit(cache, alloc, prompt, max_new, chunk, tag):
    m = matched_indices(cache, prompt)
    P = m.device_prefix_len
    E = len(prompt) - P
    total = E + max_new + 1  # schedule_policy.py:1407-1412 (page 1, no mamba / slot reserve)
    budget = alloc.create_prefill_budget(cache, num_mixed_decode_tokens=0)
    before = budget.remaining_swa
    lock = cache.lock(m.last_device_node)  # schedule_policy.py:1431 _lock_node
    try:
        needed = budget.swa_tokens(E, max_new, chunk_limit=chunk)
        rem_swa = budget.remaining_swa
        rem_tot = budget.remaining_total
        ok, lim = budget.check_prefill(extend_input_len=E, total_tokens=total, max_new_tokens=max_new,
                                       input_tokens=len(prompt), swa_host_hit_length=0, chunk_limit=chunk)
    finally:
        cache.unlock(lock)
    print(f"  ADMIT {tag}: prompt {len(prompt)} matched P={P} extend E={E} | full total {total} vs remaining "
          f"{rem_tot} | swa needed {needed} vs remaining {rem_swa} (before the lock {before}) -> "
          f"{'ADMITTED chunk_limit=' + str(lim) if ok else 'NO_TOKEN (waits)'}")
    return ok


def main():
    W, FULL, SWAN, C = 2048, 40000, 20000, 16384
    p = json.load(open("/work/serving/research/b127/hang-risk/prompts.json"))

    print("== aab3 (stalled): t00204/004 x3, then t00222/009")
    cache, alloc = build(FULL, SWAN, W)
    outs = runs("/work/serving/research/b118/aab3-cand25/runs.jsonl", "t00204/004")
    serve_prompt(cache, alloc, p["t00204/004"], outs, C)
    state("after prompt 1", cache, alloc)
    admit(cache, alloc, p["t00222/009"], 220, C, "t00222/009 (the stalled prompt)")
    admit(cache, alloc, p["t00209/013"], 220, C, "counterfactual t00209/013 (19,940)")

    print("== aab2 (passed): t00222/009 x3, t00239/010 x3, then t00209/013 is admitted")
    cache, alloc = build(FULL, SWAN, W)
    for t in ["t00222/009", "t00239/010"]:
        outs = runs("/work/serving/research/b118/aab2/runs.jsonl", t)
        admit(cache, alloc, p[t], 220, C, t)
        serve_prompt(cache, alloc, p[t], outs, C)
        state(f"after {t}", cache, alloc)
    admit(cache, alloc, p["t00209/013"], 220, C, "t00209/013")

    print("== judge-sized pools, idle server (full 3,023,881 / swa 453,582, chunk 49,152, window 2048)")
    rng = np.random.default_rng(0)
    JF, JS, JC = 3023881, 453582, 49152
    for tag, la, lb, shared, m_new in [
        ("records-like system prompt", 74160, 74160, 6138, 220),
        ("long shared prefix, E >= chunk", 131072, 131072, 81920, 4096),
        ("longest prefix, tiny extend", 131072, 131072, 130072, 4096),
        ("shared prefix = whole first chunk node", 131072, 131072, 47104, 4096),
    ]:
        cache, alloc = build(JF, JS, W)
        a = rng.integers(10, 200000, size=la).tolist()
        b = a[:shared] + rng.integers(10, 200000, size=lb - shared).tolist()
        serve_prompt(cache, alloc, a, [rng.integers(10, 200000, size=220).tolist()], JC)
        admit(cache, alloc, b, m_new, JC, f"judge: {tag} (A {la}, B {lb}, shared {shared})")


if __name__ == "__main__":
    sys.exit(main())
