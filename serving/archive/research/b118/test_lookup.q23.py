"""U6 confidence-gated substitution. The CUDA suite includes the full-window latency test."""

from array import array
from functools import partial
from statistics import median
from types import SimpleNamespace

import numpy as np
import pytest

SLOTS = 7


def reference(ids, width, n_min):
    """Return the packed winner and its LZ77 continuation using ordinary Python slices."""
    history = list(ids[-width:])
    for n in range(min(16, len(history) - 1), 2, -1):
        suffix = history[-n:]
        for i in range(len(history) - 2, n - 2, -1):
            if history[i + 1 - n : i + 1] == suffix:
                continuation = history[i + 1 :]
                while len(continuation) < SLOTS:
                    continuation += continuation
                return n * width + i, continuation[:SLOTS] if n >= n_min else None
    return -1, None


def histories(width):
    suffix = list(range(101, 121))
    edge = list(range(1, 17))
    cross_tile = (
        suffix + [981] + [900] * 134 + suffix[-16:] + [982] + [901] * 9 + suffix
    )
    at_lo = edge + [777] * (width - 32) + edge
    fixed = [
        [],
        [0],
        [0, 0],
        [0, 0, 0],
        [0] * 4,
        [7] * 33,
        [7, 8] * 23,
        [1, 2, 3, 41, 1, 2, 3, 52, 1, 2, 3],
        cross_tile,
        at_lo,
        [998] * 39 + at_lo,
        at_lo + [1001],
        [2, 3, 4, 98] + [80] * (width - 4) + [2, 3, 4],
        suffix + [91, 92, 93] + suffix,
        suffix + [91, 92, 93] + suffix,
    ]
    rng = np.random.default_rng(473)
    for n in (24, 63, 129, width + 19, 2 * width + 3):
        ids = rng.integers(0, 32, size=n).tolist()
        for size in (3, 7, 15, 16):
            start = n // 3
            fixed.append(ids + ids[start : start + size])
    return fixed


def history_arrays(streams, width):
    # Poison future and stale cells. Row zero deliberately contains a perfect repeat.
    rings = np.full((len(streams) + 1, width), 53, dtype=np.int32)
    rows = np.array([*range(len(streams), 0, -1), 0], dtype=np.int64)
    for row, stream in enumerate(streams, 1):
        start = max(0, len(stream) - width)
        rings[row, np.arange(start, len(stream)) % width] = stream[start:]
    ends = np.array(
        [len(streams[r - 1]) - 1 if r else width - 1 for r in rows], dtype=np.int64
    )
    positions = np.full((len(rows), SLOTS + 1), 9999, dtype=np.int64)
    positions[:, 0] = ends
    walk = np.arange(len(rows) * SLOTS, dtype=np.int64).reshape(-1, SLOTS) + 50000
    return rings, rows, positions, walk


def expected(streams, width, rows, walk, tags, threshold):
    out = walk.copy()
    best = np.full(len(streams) + 1, -1, dtype=np.int32)
    allow = np.all(tags[rows != 0] == 1)
    for b, row in enumerate(rows):
        if row:
            key, copied = reference(streams[row - 1], width, threshold)
            best[row] = key
            if allow and copied is not None:
                out[b] = copied
    return best, out


@pytest.mark.parametrize("threshold", [3, 16])
def test_reference(threshold):
    assert reference([1, 2, 3], 32, threshold) == (-1, None)
    assert reference([5] * 24, 64, threshold) == (16 * 64 + 22, [5] * SLOTS)
    assert reference([7, 8] * 15, 64, threshold)[1] == [7, 8, 7, 8, 7, 8, 7]
    _, chain = reference([1, 2, 3, 4, 1, 2, 3, 9, 1, 2, 3], 32, threshold)
    assert chain == ([9, 1, 2, 3, 9, 1, 2] if threshold == 3 else None)
    cases = histories(512)
    assert reference(cases[8], 512, threshold)[1][0] == 982
    assert reference(cases[9], 512, threshold)[0] == 16 * 512 + 15
    assert reference(cases[12], 512, threshold) == (-1, None)


def ungated_lookup(pool, rows, anchors, best, out, greedy, n_min=16):
    import torch
    from sglang.kernels.ops.speculative import dflash

    # Poison every score: the legacy specialization must bypass even undefined confidence.
    scores = torch.full((*out.shape, 1, 1), float("nan"), device=out.device)
    dflash.substitute_lookup(
        pool, rows, anchors, best, out, greedy, scores, n_min, conf_max=1.0
    )


@pytest.mark.parametrize("width", [64, 512])
@pytest.mark.parametrize("threshold", [3, 16])
def test_cuda_search_and_apply(width, threshold):
    import torch
    from sglang.kernels.ops.speculative import dflash

    streams = histories(width)
    rings, rows, positions, walk = history_arrays(streams, width)
    pool, device_rows, pos, out = [
        torch.from_numpy(x).cuda() for x in (rings, rows, positions, walk)
    ]
    best = pool.new_full((len(pool),), -1)
    tags = np.ones(len(rows), dtype=np.uint8)
    tags[-1] = 0  # Padded row votes greedy regardless of stale staging.
    key, _ = expected(streams, width, rows, walk, tags, threshold)
    # Check the intermediate winner even for matches below the substitution threshold.
    bs = len(rows)
    tile = 128
    dflash._lookup_tile[(bs, (width + tile - 1) // tile)](
        pool, device_rows, pos[:, 0], best, pos.stride(0), width, tile
    )
    np.testing.assert_array_equal(best.cpu().numpy(), key)
    best.fill_(-1)
    for tag_values in (tags, np.where(rows == 1, 0, tags).astype(np.uint8)):
        out.copy_(torch.from_numpy(walk))
        greedy = torch.from_numpy(tag_values).cuda()
        ungated_lookup(pool, device_rows, pos[:, 0], best, out, greedy, threshold)
        _, wanted = expected(streams, width, rows, walk, tag_values, threshold)
        np.testing.assert_array_equal(out.cpu().numpy(), wanted)
        np.testing.assert_array_equal(best.cpu().numpy(), -np.ones_like(key))
    np.testing.assert_array_equal(pool.cpu().numpy(), rings)


def seed(worker, row, ids):
    req = SimpleNamespace(
        kv=SimpleNamespace(req_pool_idx=row), full_untruncated_fill_ids=array("q", ids)
    )
    # Stub workers skip __init__: give them the vocabulary bound the R2 guard reads.
    worker.__dict__.setdefault("lookup_vocab", 202048)
    worker._seed_lookup(req)


def test_cuda_seed_store_reuse():
    import torch
    from sglang.kernels.ops.speculative import dflash
    from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

    width = 64
    worker = object.__new__(DFlashWorkerV2)
    pool = worker.history = torch.full(
        (4, width), -31, dtype=torch.int32, device="cuda"
    )
    worker.lookup_vocab = 202048  # added with the R2 guard (ids outside the vocabulary seed as -1)
    streams = [list(range(2 * width - 2)), [7, 8] * 33, [1] * 34]
    rows = torch.arange(1, 4, device="cuda")
    ends = rows.new_tensor([len(x) for x in streams])
    for row, ids in enumerate(streams, 1):
        seed(worker, row, ids)
    # Device prefill bonus at the absolute prefix length, then a non-power-of-two verify.
    pool[rows, ends % width] = pool.new_tensor([201, 202, 203])
    for row, seq in enumerate(streams, 1):
        seq.append(200 + row)
    before = pool.cpu().numpy().copy()
    for row, seq in enumerate(streams, 1):
        start = max(0, len(seq) - width)
        np.testing.assert_array_equal(
            before[row, np.arange(start, len(seq)) % width], seq[start:]
        )
    values = torch.arange(21, device="cuda").reshape(3, 7) + 1000
    counts = [7, 1, 0]
    dflash.store_lookup[(3,)](
        pool, rows, ends, values, rows.new_tensor(counts), width, 7, 8
    )
    for row, (seq, n) in enumerate(zip(streams, counts), 1):
        before[row, np.arange(len(seq), len(seq) + n) % width] = (
            np.arange(n) + 1000 + (row - 1) * 7
        )
    np.testing.assert_array_equal(pool.cpu().numpy(), before)
    # Reuse both ring cells and best-key storage after a long request.
    best = pool.new_full((4,), -1)
    for ids in ([6, 7], [1, 2, 3, 9, 1, 2, 3]):
        seed(worker, 1, ids)
        out = rows.new_full((1, SLOTS), 39001)
        ungated_lookup(
            pool,
            rows[:1],
            rows.new_tensor([len(ids) - 1]),
            best,
            out,
            rows.new_ones(1, dtype=torch.bool),
            n_min=3,
        )
        _, copied = reference(ids, width, 3)
        assert out.tolist() == [copied or [39001] * SLOTS]


@pytest.mark.parametrize("conf_max", [0.5, 1.0])
def test_cuda_graph_replay_and_sparse_verify(conf_max):
    import torch
    from sglang.kernels.ops.speculative import dflash
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.speculative.dflash_worker_v2 import (
        DFlashWorkerV2,
        _LookupSelectorDraftSampler,
    )
    from sglang.srt.speculative.draft_worker_common import (
        make_draft_sampler_capture_hook,
    )

    bs, active, width = 3, 2, 64
    model = SimpleNamespace(candidate_selector=SimpleNamespace(top_k=2))
    sampler = _LookupSelectorDraftSampler(
        draft_model=model, block_size=8, device="cuda", max_bs=bs, sampling_enabled=True
    )
    sampler.greedy_mask[-1] = 0
    worker = object.__new__(DFlashWorkerV2)
    worker._draft_sampler, worker.block_size = sampler, 8
    worker.lookup_ops = SimpleNamespace(
        substitute_lookup=partial(
            dflash.substitute_lookup, n_min=16, conf_slots=3, conf_max=conf_max
        )
    )
    pool = worker.history = torch.full((3, width), 5, dtype=torch.int32, device="cuda")
    best = worker.lookup_best = pool.new_full((3,), -1)
    rows = torch.tensor([1, 2, 0], device="cuda")
    positions = rows.new_zeros((bs, 8))
    batch = SimpleNamespace(
        req_pool_indices=rows,
        positions=positions.flatten(),
        input_ids=positions.flatten(),
    )
    prefix = list(range(100, 116))

    def stage_history(copies):
        for row, copied in enumerate(copies, 1):
            ids = prefix + copied + [97] + prefix
            seed(worker, row, ids)
            positions[row - 1, 0] = len(ids) - 1
        positions[-1, 0] = 63

    copies = [list(range(301, 308)), list(range(401, 408))]
    stage_history(copies)
    candidates = torch.arange(bs * SLOTS * 2, device="cuda").reshape(bs, SLOTS, 2)
    scores = torch.zeros((bs, SLOTS, 2, 2), device="cuda")
    scores[..., 1] = 1
    model.compute_candidates = lambda hidden: (
        candidates.view(-1, 2),
        candidates.view(-1, 2),
    )
    model.candidate_selector.build_lattice = lambda **kwargs: scores.clone()
    model.candidate_selector.sample_path = dflash.selector_walk_triton
    sampler_hook = make_draft_sampler_capture_hook(sampler)

    def step():
        output = LogitsProcessorOutput(
            next_token_logits=None, hidden_states=scores.new_zeros((bs * 8, 1))
        )
        sampler_hook(None, output, batch, bs * 8)
        worker._capture_lookup(None, output, batch, bs * 8)
        return output

    sampler.stage_sampling_params(bs=active, sampling_info=None)
    step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = step()
    assert captured._dflash_lookup_scores is sampler.lookup_scores
    assert captured._dflash_lookup_scores.data_ptr() != scores.data_ptr()
    # A later bucket can replace the sampler's temporary reference.
    sampler.lookup_scores = None

    def check(substituted):
        graph.replay()
        walked, q = dflash.selector_walk_triton(
            candidate_ids=candidates,
            scores=scores,
            uniforms=sampler.uniforms,
            temperatures=sampler.temperatures,
            greedy_mask=sampler.greedy_mask,
        )
        for b in substituted:
            walked[b].copy_(rows.new_tensor(copies[b]))
        torch.testing.assert_close(
            captured._dflash_lookup_scores, scores, equal_nan=True
        )
        torch.testing.assert_close(sampler.out.view(bs, SLOTS), walked, atol=0, rtol=0)
        torch.testing.assert_close(sampler.q_out, q, atol=0, rtol=0)
        assert torch.equal(sampler.candidate_out, candidates)
        assert best.tolist() == [-1] * 3

    check([0, 1])
    copies[0] = list(range(601, 608))
    stage_history(copies)
    check([0, 1])
    scores[0, ..., 1] = 15
    check([0, 1] if conf_max >= 1.0 else [1])
    scores[0, 0, 0, 0] = float("nan")
    check([0, 1] if conf_max >= 1.0 else [1])
    for top_ks in (
        [1, 5],
        [1, 1],
    ):  # Real mixed route, then conservatively filtered sparse route.
        info = SimpleNamespace(
            temperatures=torch.ones((active, 1), device="cuda"),
            top_ks=rows.new_tensor(top_ks),
            is_all_greedy=False,
        )
        sampler.stage_sampling_params(bs=active, sampling_info=info)
        check([])
    info.is_all_greedy = True
    sampler.stage_sampling_params(bs=active, sampling_info=info)
    check([0, 1] if conf_max >= 1.0 else [1])


@pytest.mark.parametrize("slots", [1, 3])
def test_cuda_eager_selector_gate(slots):
    import torch
    from sglang.kernels.ops.speculative import dflash
    from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

    bs, k = 2, 4
    worker = object.__new__(DFlashWorkerV2)
    worker.block_size = slots + 1
    worker._selector_sampling_enabled = True
    worker.history = torch.arange(64, dtype=torch.int32, device="cuda").repeat(3, 1) % 2
    worker.lookup_best = worker.history.new_full((3,), -1)
    worker.lookup_ops = SimpleNamespace(
        substitute_lookup=partial(
            dflash.substitute_lookup, n_min=16, conf_slots=3, conf_max=0.5
        )
    )
    ids = torch.arange(bs * slots * k, device="cuda").reshape(bs, slots, k) + 100
    scores = torch.zeros((bs, slots, k, k), device="cuda")
    scores[1, ..., 0] = 12
    selector = SimpleNamespace(
        build_lattice=lambda **kwargs: scores, sample_path=dflash.selector_walk_triton
    )
    worker.selector = selector
    worker.draft_model = SimpleNamespace(
        candidate_selector=selector,
        compute_candidates=lambda hidden: (ids.view(-1, k), ids.view(-1, k)),
        lm_head=None,
    )
    positions = ids.new_full((bs, slots + 1), 31)
    batch = SimpleNamespace(
        req_pool_indices=ids.new_tensor([1, 2]), positions=positions
    )
    hidden = scores.new_zeros((bs * (slots + 1), 1))
    stock = ids[:, :, 0]
    chain = torch.arange(slots, device="cuda") % 2

    def propose(info):
        return worker._propose_selector_block(
            draft_logits_output=SimpleNamespace(hidden_states=hidden),
            bs=bs,
            lm_head=object(),
            anchor_token_ids=positions[:, 0],
            sampling_info=info,
            lookup_batch=batch,
        )

    assert torch.equal(propose(None), torch.stack((chain, stock[1])))
    # Each row still walks greedily but a filtered sparse verifier vetoes copying.
    info = SimpleNamespace(
        is_all_greedy=False, temperatures=scores.new_ones(bs), top_ks=ids.new_ones(bs)
    )
    assert torch.equal(propose(info), stock)
    assert torch.equal(worker._selector_sample[0], ids)
    scores[0, ..., 0] = 12
    assert torch.equal(propose(None), stock)


@pytest.mark.parametrize("bs", [1, 4, 16, 32])
def test_cuda_full_window_latency(bs, capsys):
    import torch
    from sglang.kernels.ops.speculative import dflash

    width = dflash.W
    rng = np.random.default_rng(593)
    pool = torch.empty((bs + 1, width), dtype=torch.int32, device="cuda")
    rows = torch.arange(1, bs + 1, device="cuda")
    positions = rows.new_full((bs, SLOTS + 1), width - 1)
    best = pool.new_full((bs + 1,), -1)
    out = rows.new_empty((bs, SLOTS))
    greedy = rows.new_ones(bs, dtype=torch.uint8)

    host_scores = rng.normal(0, 0.25, (bs, SLOTS, 16, 16)).astype(np.float32)
    scores = torch.from_numpy(host_scores).cuda()
    ref = confidence_reference(host_scores, dflash.CONF_SLOTS)

    def lookup(limit):
        dflash.substitute_lookup(
            pool, rows, positions[:, 0], best, out, greedy, scores, conf_max=limit
        )

    dummy = rows.new_zeros(1)
    replay_base = torch.cuda.CUDAGraph()
    with torch.cuda.graph(replay_base):
        dummy.add_(1)

    def measure(calls):
        start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        samples = {name: [] for name in calls}
        for group in range(9):
            for name in list(calls) if group % 2 == 0 else list(reversed(calls)):
                call = calls[name]
                start.record()
                for _ in range(12):
                    call()
                stop.record()
                stop.synchronize()
                samples[name].append(start.elapsed_time(stop) * 1000 / 12)
        return {name: np.array(values) for name, values in samples.items()}

    for distribution in ("sparse", "periodic"):
        if distribution == "sparse":
            rings = rng.integers(100, 32000, size=(bs + 1, width), dtype=np.int32)
            rings[:, 300:316] = np.arange(16)  # unique, guaranteed 16-token match
            rings[:, -16:] = rings[:, 300:316]
            expected_copy = rings[1:, 316 : 316 + SLOTS]
        else:
            rings = np.tile(np.arange(width, dtype=np.int32) % 4, (bs + 1, 1))
            expected_copy = rings[1:, :SLOTS]
        pool.copy_(torch.from_numpy(rings))
        calls = {"base": replay_base.replay}
        for arm, limit in (("bypass", 1.0), ("gate", dflash.CONF_MAX)):
            run = partial(lookup, limit)
            out.fill_(-1)
            run()
            wanted = np.where(
                ((ref < limit) | (limit >= 1))[:, None], expected_copy, -1
            )
            np.testing.assert_array_equal(out.cpu().numpy(), wanted)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run()
            for _ in range(4):
                graph.replay()
            calls["eager_" + arm], calls["graph_" + arm] = run, graph.replay
        times = measure(calls)
        base = times["base"]
        bypass = times["graph_bypass"]
        gate = times["graph_gate"]
        with capsys.disabled():
            print(
                f"U6 lookup W={width} bs={bs} history={distribution} "
                f"eager_bypass_us={median(times['eager_bypass']):.2f} "
                f"eager_gate_us={median(times['eager_gate']):.2f} "
                f"graph_bypass_net_us={median(bypass - base):.2f} "
                f"graph_gate_net_us={median(gate - base):.2f} "
                f"graph_gate_delta_us={median(gate - bypass):+.2f}",
                flush=True,
            )


@pytest.mark.parametrize("width", [64, 512])
def test_cpu_kernel_bodies(width):
    from lookup_cpu import Kernels, compare, pointer

    rng = np.random.default_rng(881)
    kernels = Kernels()
    streams = histories(width)
    for _ in range(60):
        ids = rng.integers(0, 6, int(rng.integers(4, 2 * width + 1))).tolist()
        n = int(rng.integers(3, min(len(ids), 17) + 1))
        offset = int(rng.integers(len(ids) - n + 1))
        streams.append(ids + ids[offset : offset + n])
    for threshold in [3, 8, 16]:
        compare(kernels, streams, width, threshold, history_arrays, expected, rng)
    for _ in range(20):
        pool = rng.integers(0, 30, (5, width), dtype=np.int32)
        rows = rng.permutation(np.arange(1, 5))
        ends = rng.integers(0, 4 * width, 4)
        values = rng.integers(0, 30, (4, 7))
        counts = rng.integers(0, 8, 4)
        wanted = pool.copy()
        for b, row in enumerate(rows):
            cols = np.arange(counts[b])
            wanted[row, (ends[b] + 1 + cols) % width] = values[b, : counts[b]]
            kernels.program = [b]
            kernels.store_lookup(
                pointer(pool),
                pointer(rows),
                pointer(ends),
                pointer(values),
                pointer(counts),
                width,
                7,
                8,
            )
        np.testing.assert_array_equal(pool, wanted)


def long_key_history(width):
    base = list(range(100, 116))
    return (
        [700] * (2 * width - 100)
        + base
        + [900] * 7
        + [800] * 43
        + base
        + [901] * 7
        + [6]
        + base
    )


@pytest.mark.parametrize("width", [65536, 131072])
def test_cpu_larger_window(width):
    from lookup_cpu import Kernels, compare

    ids = long_key_history(width)
    key, chain = reference(ids, width, 16)
    assert key % width > width - 128 and chain == [901] * SLOTS
    compare(
        Kernels(),
        [ids],
        width,
        16,
        history_arrays,
        expected,
        np.random.default_rng(217),
    )


@pytest.mark.parametrize("width", [65536, 131072])
def test_cuda_larger_window(width):
    import torch

    ids = long_key_history(width)
    rings, rows, positions, walk = history_arrays([ids], width)
    pool, device_rows, pos, out = [
        torch.from_numpy(v).cuda() for v in (rings, rows, positions, walk)
    ]
    best = pool.new_full((len(pool),), -1)
    ungated_lookup(pool, device_rows, pos[:, 0], best, out, device_rows != 0)
    assert out[0].tolist() == [901] * SLOTS
    assert out[1].tolist() == walk[1].tolist()


def test_cpu_all_thresholds():
    from lookup_cpu import Kernels, compare

    width = 64
    streams = []
    for n in range(3, 17):
        suffix = list(range(n))
        streams.append(suffix + [998] + suffix)
        assert reference(streams[-1], width, 3)[0] // width == n
    kernels = Kernels()
    rng = np.random.default_rng(71)
    for threshold in range(3, 17):
        compare(kernels, streams, width, threshold, history_arrays, expected, rng)


def test_cuda_sampling_staging_matches_stock():
    import torch
    from sglang.srt.speculative.dflash_worker_v2 import (
        _LookupSelectorDraftSampler,
        _SelectorDraftSampler,
    )

    bs, cap = 133, 142
    model = SimpleNamespace(candidate_selector=SimpleNamespace(top_k=2))
    kwargs = dict(
        draft_model=model,
        block_size=8,
        device="cuda",
        max_bs=cap,
        sampling_enabled=True,
    )
    stock, lookup = (
        _SelectorDraftSampler(**kwargs),
        _LookupSelectorDraftSampler(**kwargs),
    )
    raw = torch.linspace(-1, 2, 2 * bs, device="cuda")
    raw[:9:2] = raw.new_tensor([float("nan"), float("inf"), -float("inf"), 0, 1])
    ks = torch.arange(3 * bs, device="cuda")[::3] % 5
    for all_greedy in (False, True):
        info = SimpleNamespace(
            temperatures=raw[::2, None], top_ks=ks[:, None], is_all_greedy=all_greedy
        )
        for sampler in (stock, lookup):
            sampler.stage_sampling_params(bs=bs, sampling_info=info)
        torch.testing.assert_close(
            stock.temperatures, lookup.temperatures, atol=0, rtol=0, equal_nan=True
        )
        assert torch.equal(stock.greedy_mask, lookup.greedy_mask.bool())
        assert torch.equal(
            lookup.greedy_mask[:bs],
            stock.greedy_mask[:bs].byte() * (1 if all_greedy else 2),
        )


def confidence_reference(scores, slots):
    """Follow NumPy's greedy indices and multiply their explicitly normalized probabilities."""
    result = np.ones(len(scores), dtype=np.float64)
    with np.errstate(invalid="ignore"):
        for b, lattice in enumerate(scores):
            parent = 0
            for edges in lattice[:slots]:
                row = edges[parent].astype(np.float64)
                parent = int(np.argmax(row))
                w = np.exp(row - row.max())
                result[b] *= w[parent] / w.sum()
    return result


def confidence_lattices(k, dtype):
    rng = np.random.default_rng(209)
    x = rng.normal(0, 3, (48, SLOTS, k, k)).astype(dtype)
    # At an exact tie, choosing child 0 gives confidence 0.5 at every depth.
    # Choosing child 1 instead would visit a uniform second row.
    x[0] = -np.inf
    x[0, :, :, 0] = 0
    x[0, 0, 0, 1] = 0
    x[0, 1, 1] = 0
    x[1, 0, 0, :2] = [np.inf, np.nan]
    x[2, 0, 0, :2] = [np.inf, np.inf]
    x[3, 0, 0] = -np.inf
    x[4] = -np.inf
    x[4, :, :, -1] = 8  # Finite picked logit, all other weights zero.
    x[5] = x[4]
    x[5, 1, -1, 0] = np.nan  # Only reached at depth >= 2.
    x[6] = x[4]
    x[6, 1, 0, 0] = np.nan  # Off the greedy path.
    x[7] = x[4]
    x[7, 1, -1, 0] = 8  # Tied second slot selects child 0.
    x[7, 2, 0] = 0
    x[8] = 0
    return x


def confidence_case(k, dtype):
    scores = confidence_lattices(k, dtype)
    bs = len(scores)
    base = np.full((*scores.shape, 2), np.nan, dtype=dtype)
    view = base[..., 1].swapaxes(2, 3)
    view[:] = scores
    streams = [[7, 8] * 16] * bs
    ring, rows, pos, walk = history_arrays(streams, 64)
    # Drop padding for this isolated numeric test and use reversed request slots.
    return base, view, ring, rows[:-1], pos[:-1], walk[:-1]


@pytest.mark.parametrize("k,dtype", [(2, np.float32), (16, np.float16)])
def test_cpu_confidence(k, dtype):
    from lookup_cpu import Kernels, pointer

    base, scores, ring, rows, pos, walk = confidence_case(k, dtype)
    bs = len(rows)
    kernels = Kernels()
    raw_scores = pointer(base) + 1
    strides = tuple(i // scores.itemsize for i in scores.strides)
    tags = pointer(np.ones(bs, dtype=np.uint8))
    copies = np.broadcast_to(np.array([7, 8, 7, 8, 7, 8, 7]), walk.shape)
    for depth in (1, 2, 3):
        ref = confidence_reference(scores, depth)
        assert ref[0] == 0.5 and ref[4] == ref[6] == 1
        assert np.isnan(ref[1:4]).all()
        assert np.isnan(ref[5]) == (depth >= 2)
        assert ref[7] == (1.0 if depth == 1 else 0.5 if depth == 2 else 0.5 / k)
        with np.errstate(invalid="ignore"):
            actual = [
                kernels._walk_confidence(raw_scores, b, strides, k, depth)
                for b in range(bs)
            ]
            np.testing.assert_allclose(
                actual, ref, rtol=1e-6, atol=1e-7, equal_nan=True
            )
            for limit in (
                0.0,
                0.25,
                0.5,
                np.nextafter(np.float32(0.5), np.float32(1)).item(),
                1.0,
                1.2,
            ):
                out = walk.copy()
                best = np.full(len(ring), 16 * 64 + 29, dtype=np.int32)
                for b in range(bs):
                    kernels.program = [b]
                    kernels._apply_lookup(
                        pointer(ring),
                        pointer(rows),
                        pointer(pos),
                        pointer(best),
                        pointer(out),
                        tags,
                        pos.shape[1],
                        64,
                        SLOTS,
                        16,
                        bs,
                        64,
                        8,
                        raw_scores,
                        strides,
                        k,
                        depth,
                        limit,
                    )
                wanted = np.where(((ref < limit) | (limit >= 1))[:, None], copies, walk)
                np.testing.assert_array_equal(out, wanted)
                assert (best[rows] == -1).all()


@pytest.mark.parametrize("k,dtype", [(2, np.float32), (16, np.float16)])
def test_cuda_confidence(k, dtype):
    import torch
    from lookup_confidence_probe import read_confidence
    from sglang.kernels.ops.speculative import dflash

    base, scores, ring, rows, pos, walk = confidence_case(k, dtype)
    device_scores = torch.from_numpy(base).cuda()[..., 1].transpose(2, 3)
    pool, device_rows, positions, original = [
        torch.from_numpy(x).cuda() for x in (ring, rows, pos, walk)
    ]
    bs = len(rows)
    best = pool.new_full((len(pool),), -1)
    greedy = device_rows.new_ones(bs, dtype=torch.uint8)
    conf = torch.empty(bs, dtype=torch.float32, device="cuda")
    copies = np.broadcast_to([7, 8, 7, 8, 7, 8, 7], walk.shape)
    for depth in (1, 2, 3):
        ref = confidence_reference(scores, depth)
        read_confidence[(bs,)](device_scores, conf, device_scores.stride(), k, depth)
        np.testing.assert_allclose(
            conf.cpu().numpy(), ref, rtol=2e-6, atol=1e-7, equal_nan=True
        )
        # Equality blocks the copy; one float32 ULP above the tie admits it.
        for limit in (
            0.5,
            np.nextafter(np.float32(0.5), np.float32(1)).item(),
            1.0,
            1.2,
        ):
            out = original.clone()
            dflash.substitute_lookup(
                pool,
                device_rows,
                positions[:, 0],
                best,
                out,
                greedy,
                device_scores,
                n_min=16,
                conf_max=limit,
                conf_slots=depth,
            )
            wanted = np.where(((ref < limit) | (limit >= 1))[:, None], copies, walk)
            np.testing.assert_array_equal(out.cpu().numpy(), wanted)
            assert (best == -1).all().item()
