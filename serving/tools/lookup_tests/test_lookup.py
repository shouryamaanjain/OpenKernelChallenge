"""Request-local lookup, armed and fork gates, replay, and full-window latency."""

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
        pool,
        rows,
        anchors,
        best,
        out,
        greedy,
        scores,
        n_min,
        conf_max=1.0,
        fork_max=0.0,
        fork_agree=0.0,
        fork_split=0.0,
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
    best = pool.new_full((2, len(pool)), -1)
    tags = np.ones(len(rows), dtype=np.uint8)
    tags[-1] = 0  # Padded row votes greedy regardless of stale staging.
    key, _ = expected(streams, width, rows, walk, tags, threshold)
    # Check the intermediate winner even for matches below the substitution threshold.
    bs = len(rows)
    tile = 128
    dflash._lookup_tile[(bs, (width + tile - 1) // tile)](
        pool, device_rows, pos[:, 0], best, pos.stride(0), width, tile
    )
    np.testing.assert_array_equal(best[0].cpu().numpy(), key)
    best.fill_(-1)
    for tag_values in (tags, np.where(rows == 1, 0, tags).astype(np.uint8)):
        out.copy_(torch.from_numpy(walk))
        greedy = torch.from_numpy(tag_values).cuda()
        ungated_lookup(pool, device_rows, pos[:, 0], best, out, greedy, threshold)
        _, wanted = expected(streams, width, rows, walk, tag_values, threshold)
        np.testing.assert_array_equal(out.cpu().numpy(), wanted)
        assert (best == -1).all().item()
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
    worker.lookup_vocab = (
        202048  # added with the R2 guard (ids outside the vocabulary seed as -1)
    )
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
    best = pool.new_full((2, 4), -1)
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
@pytest.mark.parametrize("fork_max", [0.0, 0.95])
def test_cuda_graph_replay_and_sparse_verify(conf_max, fork_max):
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
            dflash.substitute_lookup,
            n_min=16,
            conf_slots=3,
            conf_max=conf_max,
            fork_max=fork_max,
            fork_agree=fork_max,
            fork_split=fork_max,
        )
    )
    pool = worker.history = torch.full((3, width), 5, dtype=torch.int32, device="cuda")
    best = worker.lookup_best = pool.new_full((2, 3), -1)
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
        assert best.tolist() == [[-1] * 3] * 2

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

    # Shorten the first match to four. Only the fork can fire on this request.
    short = prefix[-4:] + copies[0] + [97] + prefix[-4:]
    seed(worker, 1, short)
    positions[0, 0] = len(short) - 1
    scores[0].zero_()
    scores[0, ..., 1] = 1
    check([1])
    candidates[0, 0, 1] = copies[0][0]  # Same scores. The new walk extends m to 4+1.
    check([0, 1] if fork_max > 0 else [1])
    scores[0, 1, 1, 1] = 15  # Same walk. The fork probability now exceeds the cutoff.
    check([1])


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
    worker.lookup_best = worker.history.new_full((2, 3), -1)
    worker.lookup_ops = SimpleNamespace(
        substitute_lookup=partial(
            dflash.substitute_lookup,
            n_min=16,
            conf_slots=3,
            conf_max=0.5,
            fork_agree=0.95,
            fork_split=0.95,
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
    best = pool.new_full((2, bs + 1), -1)
    out = rows.new_empty((bs, SLOTS))
    greedy = rows.new_ones(bs, dtype=torch.uint8)

    a = np.arange(bs) % SLOTS
    host_scores = rng.normal(0, 0.25, (bs, SLOTS, 16, 16)).astype(np.float32)
    host_scores[..., 0] += 12
    host_scores[np.arange(0, bs, 2), a[::2]] = 0
    scores = torch.from_numpy(host_scores).cuda()
    staged_walk = torch.empty_like(out)

    def lookup(limit, fork_max, fork_agree, fork_split):
        # A real step always has a fresh walk. Repeated replays must exercise the fork.
        out.copy_(staged_walk)
        dflash.substitute_lookup(
            pool,
            rows,
            positions[:, 0],
            best,
            out,
            greedy,
            scores,
            conf_max=limit,
            fork_max=fork_max,
            fork_agree=fork_agree,
            fork_split=fork_split,
        )

    replay_base = torch.cuda.CUDAGraph()
    with torch.cuda.graph(replay_base):
        out.copy_(staged_walk)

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
        walk = np.where(
            np.arange(SLOTS) < a[:, None],
            expected_copy,
            rng.integers(40000, 50000, size=(bs, SLOTS)),
        )
        staged_walk.copy_(torch.from_numpy(walk))
        calls = {"base": replay_base.replay}
        for arm, limit, fork_max, fork_agree, fork_split in (
            ("bypass", 1.0, 0.0, 0.0, 0.0),
            ("armed", dflash.CONF_MAX, 0.0, 0.0, 0.0),
            (
                "union",
                dflash.CONF_MAX,
                dflash.FORK_MAX,
                dflash.FORK_MAX,
                dflash.FORK_MAX,
            ),
            (
                "consensus",
                dflash.CONF_MAX,
                dflash.FORK_MAX,
                dflash.FORK_AGREE,
                dflash.FORK_SPLIT,
            ),
        ):
            run = partial(lookup, limit, fork_max, fork_agree, fork_split)
            run()
            wanted = union_reference(
                np.full(bs, 16),
                expected_copy,
                walk,
                host_scores,
                conf_max=limit,
                fork_max=fork_max,
                fork_agree=fork_agree,
                fork_split=fork_split,
                second_m=np.full(bs, 16 if distribution == "periodic" else -1),
                second_chain=expected_copy,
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
        armed = times["graph_armed"]
        union = times["graph_union"]
        consensus = times["graph_consensus"]
        with capsys.disabled():
            print(
                f"U8 lookup W={width} bs={bs} history={distribution} "
                f"eager_union_with_reset_us={median(times['eager_union']):.2f} "
                f"graph_bypass_net_us={median(bypass - base):.2f} "
                f"graph_armed_net_us={median(armed - base):.2f} "
                f"graph_union_net_us={median(union - base):.2f} "
                f"graph_consensus_net_us={median(consensus - base):.2f} "
                f"graph_consensus_minus_union_us={median(consensus - union):+.2f}",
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
    best = pool.new_full((2, len(pool)), -1)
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


def walk_probabilities(scores):
    """T=1 probability at each stock greedy pick, following first-NaN / first-max parents."""
    bs, slots = scores.shape[:2]
    result = np.empty((bs, slots), dtype=np.float64)
    batch = np.arange(bs)
    parent = np.zeros(bs, dtype=int)
    with np.errstate(invalid="ignore"):
        for slot in range(slots):
            logits = scores[batch, slot, parent].astype(np.float64)
            parent = logits.argmax(axis=1)
            w = np.exp(logits - logits.max(axis=1, keepdims=True))
            result[:, slot] = w[batch, parent] / w.sum(axis=1)
    return result


def confidence_reference(scores, slots):
    return walk_probabilities(scores[:, :slots]).prod(axis=1)


def union_reference(
    m,
    chain,
    walk,
    scores,
    *,
    n_min=12,
    conf_max=0.7,
    conf_slots=3,
    fork_min=5,
    fork_max=0.95,
    fork_agree=0.999,
    fork_split=0.5,
    second_m=None,
    second_chain=None,
):
    p = walk_probabilities(scores)
    a = (chain == walk).cumprod(axis=1).sum(axis=1)
    slots = walk.shape[1]
    valid = (m >= 3) & (chain >= 0).all(axis=1) & (a < slots)
    armed = (m >= n_min) & (
        (conf_max >= 1) | (p[:, :conf_slots].prod(axis=1) < conf_max)
    )
    p_fork = p[np.arange(len(walk)), np.minimum(a, slots - 1)]
    cutoff = fork_max
    if second_chain is not None:
        has_second = (second_m == m) & (second_chain >= 0).all(axis=1)
        g = (second_chain == chain).cumprod(axis=1).sum(axis=1)
        cutoff = np.where(has_second, np.where(g > a, fork_agree, fork_split), fork_max)
    fork = (cutoff > 0) & (m + a >= fork_min) & (p_fork < cutoff)
    return np.where((valid & (armed | fork))[:, None], chain, walk)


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
                kernels._walk_confidence(raw_scores, b, strides, k, depth, 0, depth)[0]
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
                        5,
                        (0.0,) * 3,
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
    best = pool.new_full((2, len(pool)), -1)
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
                fork_max=0.0,
                fork_agree=0.0,
                fork_split=0.0,
            )
            wanted = np.where(((ref < limit) | (limit >= 1))[:, None], copies, walk)
            np.testing.assert_array_equal(out.cpu().numpy(), wanted)
            assert (best == -1).all().item()


def fork_cases():
    """An actual pair of occurrences per request, with controlled m, agreement and odds."""
    rng = np.random.default_rng(813)
    kinds = (
        "random",
        "below",
        "above",
        "both",
        "armed_only",
        "tie",
        "nan_parent",
        "nan_fork",
        "posinf_fork",
        "neginf_fork",
        "negative_id",
    )
    cases = [
        (m, a, kind)
        for m in (2, 3, 4, 5, 11, 12, 16)
        for a in range(SLOTS + 1)
        for kind in kinds
    ]
    bs, k, width = len(cases), 4, 64
    ring = np.full((bs + 1, width), -1, dtype=np.int32)
    rows = rng.permutation(np.arange(1, bs + 1, dtype=np.int64))
    end = np.empty(bs, dtype=np.int64)
    chain = rng.integers(1000, 8000, size=(bs, SLOTS), dtype=np.int32)
    walk = rng.integers(1000, 8000, size=(bs, SLOTS), dtype=np.int64)
    scores = rng.normal(0, 3, (bs, SLOTS, k, k)).astype(np.float32)
    for b, (m, a, kind) in enumerate(cases):
        if kind == "negative_id" and a < SLOTS:
            chain[b, a] = -1
        # Equal tokens after the first disagreement do not extend the prefix.
        same = (np.arange(SLOTS) < a) | (
            (np.arange(SLOTS) > a) & (rng.random(SLOTS) < 0.5)
        )
        walk[b, same] = chain[b, same]
        if a < SLOTS:
            walk[b, a] = rng.integers(10000, 11000)
        marker = np.arange(m, dtype=np.int32)
        history = np.concatenate((marker, chain[b], [999], marker))
        end[b] = len(history) - 1
        ring[rows[b], : len(history)] = history
        if kind == "random":
            continue
        x = scores[b]
        x.fill(-np.inf)
        x[..., 0] = 0  # Finite deterministic row, including at all off-path parents.
        if kind in ("armed_only", "both", "nan_fork", "posinf_fork", "neginf_fork"):
            x[0] = (
                0  # Armed confidence <= 0.25 unless its prefix includes an undefined row.
            )
        if a == SLOTS:
            continue
        if kind in ("below", "above", "both", "armed_only"):
            # Adjacent FP32 logits. Both softmax probabilities round to FP32 0.95.
            gap = np.float32(np.log(19.0))
            if kind in ("above", "armed_only"):
                gap = np.nextafter(gap, np.float32(np.inf))
            x[a] = -np.inf
            x[a, :, 0] = gap
            x[a, :, 1] = 0
        elif kind in ("tie", "nan_parent") and a:
            # Only the first tied maximum / first NaN leads to a low-probability fork.
            x[a - 1] = (
                [-np.inf, 3, 3, 0] if kind == "tie" else [np.inf, np.nan, np.nan, 0]
            )
            x[a, 1] = 0
        elif kind in ("nan_fork", "posinf_fork", "neginf_fork"):
            x[a] = {"nan_fork": np.nan, "posinf_fork": np.inf, "neginf_fork": -np.inf}[
                kind
            ]
        elif kind == "negative_id":
            x[a] = 0

    m = np.array([case[0] for case in cases])
    return cases, m, ring, rows, end, chain, walk, scores


def test_fork_reference_boundaries():
    cases, m, _, _, _, chain, walk, scores = fork_cases()
    p = walk_probabilities(scores)
    armed = union_reference(m, chain, walk, scores, fork_max=0.0)
    fork = union_reference(m, chain, walk, scores, conf_max=0.0)
    union = union_reference(m, chain, walk, scores)

    for match, agree, take in (
        (3, 1, False),
        (3, 2, True),
        (4, 0, False),
        (4, 1, True),
        (5, 0, True),
    ):
        b = cases.index((match, agree, "below"))
        assert p[b, agree] < 0.95 and np.float32(p[b, agree]) == np.float32(0.95)
        np.testing.assert_array_equal(union[b], chain[b] if take else walk[b])
        b = cases.index((match, agree, "above"))
        assert p[b, agree] > 0.95 and np.float32(p[b, agree]) == np.float32(0.95)
        np.testing.assert_array_equal(union[b], walk[b])
    for kind, arm_on, fork_on in (
        ("armed_only", True, False),
        ("below", False, True),
        ("both", True, True),
        ("above", False, False),
        ("nan_fork", True, False),
        ("posinf_fork", True, False),
        ("neginf_fork", True, False),
    ):
        b = cases.index((12, 4, kind))
        for out, take in ((armed, arm_on), (fork, fork_on), (union, arm_on or fork_on)):
            np.testing.assert_array_equal(out[b], chain[b] if take else walk[b])
    for kind in ("tie", "nan_parent"):
        b = cases.index((4, 1, kind))
        assert p[b, 1] == 0.25
        np.testing.assert_array_equal(union[b], chain[b])


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_union_kernel(device):
    _, m, ring, rows, end, chain, walk, scores = fork_cases()
    bs, slots = walk.shape
    width = ring.shape[1]
    tags = np.ones(bs, dtype=np.uint8)
    if device == "cuda":
        import torch
        from sglang.kernels.ops.speculative import dflash

        pool, reqs, anchors, greedy, lattice, original = [
            torch.from_numpy(x).cuda() for x in (ring, rows, end, tags, scores, walk)
        ]
        best = pool.new_full((2, len(pool)), -1)
    else:
        from lookup_cpu import Kernels, pointer

        kernels = Kernels()
        pool, reqs, anchors, greedy, lattice = [
            pointer(x) for x in (ring, rows, end, tags, scores)
        ]
        keys = np.full(len(ring), -1, dtype=np.int32)
        for b in range(bs):
            kernels.program = (b, 0)
            kernels._lookup_tile(pool, reqs, anchors, pointer(keys), 1, width, 128)
        np.testing.assert_array_equal(
            keys[rows], np.where(m >= 3, m * width + m - 1, -1)
        )
        strides = tuple(s // scores.itemsize for s in scores.strides)
    for options in (
        {},
        {"fork_max": 0.0},
        {"conf_max": 0.0},
        {"conf_max": 0.0, "fork_max": 0.25},
        {"conf_max": 0.0, "fork_max": np.nextafter(0.25, 1.0).item()},
        {"fork_min": 9, "fork_max": 0.6},
        {"conf_max": 1.0},
        {"conf_max": 1.0, "fork_max": 0.0},
    ):
        fork_limit = options.get("fork_max", 0.95)
        options = dict(options, fork_agree=fork_limit, fork_split=fork_limit)
        wanted = union_reference(m, chain, walk, scores, **options)
        limit = options.get("conf_max", 0.7)
        if fork_limit == 0.0:
            # Direct armed-only oracle, independent of agreement and fork probability.
            old_gate = (m >= 12) & (
                (limit >= 1) | (confidence_reference(scores, 3) < limit)
            )
            old_gate &= (chain >= 0).all(axis=1)
            np.testing.assert_array_equal(
                wanted, np.where(old_gate[:, None], chain, walk)
            )
        if device == "cuda":
            out = original.clone()
            dflash.substitute_lookup(
                pool, reqs, anchors, best, out, greedy, lattice, **options
            )
            actual = out.cpu().numpy()
            assert (best == -1).all().item()
        else:
            best = keys.copy()
            actual = walk.copy()
            with np.errstate(invalid="ignore"):
                for b in range(bs):
                    kernels.program = (b,)
                    kernels._apply_lookup(
                        pool,
                        reqs,
                        anchors,
                        pointer(best),
                        pointer(actual),
                        greedy,
                        1,
                        width,
                        slots,
                        12,
                        bs,
                        1 << (bs - 1).bit_length(),
                        8,
                        lattice,
                        strides,
                        scores.shape[-1],
                        3,
                        limit,
                        options.get("fork_min", 5),
                        (fork_limit,) * 3,
                    )
            assert np.all(best == -1)
        np.testing.assert_array_equal(actual, wanted)


def test_cpu_unmodified_proposal_has_no_store():
    from lookup_cpu import Kernels, pointer

    # A fully shared seven-token proposal and an invalid continuation both return
    # before reading any lattice row or issuing even an identical output store.
    kernels = Kernels()
    kernels.program = (0,)
    ring = np.zeros((2, 64), dtype=np.int32)
    ring[1, 16:23] = np.arange(SLOTS)
    proposal = np.arange(SLOTS, dtype=np.int64)
    proposal.flags.writeable = False
    for invalid in (False, True):
        if invalid:
            ring[1, 18] = -1
        best = np.array([-1, 16 * 64 + 15], dtype=np.int32)
        kernels._apply_lookup(
            pointer(ring),
            pointer(np.array([1])),
            pointer(np.array([40])),
            pointer(best),
            pointer(proposal),
            pointer(np.array([1], dtype=np.uint8)),
            1,
            64,
            SLOTS,
            12,
            1,
            1,
            8,
            None,
            (0, 0, 0, 0),
            4,
            3,
            0.7,
            5,
            (0.95,) * 3,
        )
        assert best.tolist() == [-1, -1]


def two_matches(tokens, width):
    """Rank distinct ends by (suffix length capped at 16, end), then form their copies."""
    history = list(tokens[-width:])
    matches = []
    for end in range(len(history) - 1):
        m = 0
        while m < min(16, end + 1) and history[end - m] == history[-1 - m]:
            m += 1
        if m >= 3:
            matches.append((m, end))
    result = []
    for m, end in sorted(matches, reverse=True)[:2]:
        observed = history[end + 1 :]
        result.append(
            (m * width + end, [observed[j % len(observed)] for j in range(SLOTS)])
        )
    return (result + [(-1, [-1] * SLOTS)] * 2)[:2]


def check_consensus_batch(
    device, streams, width, proposals, lattices, policies, veto=False
):
    """Exercise both search passes independently and the actual public launch wrapper."""
    pool, rows, pos, walk = history_arrays(streams, width)
    bs = len(rows)
    walk[:-1] = proposals[::-1]
    scores = np.concatenate((lattices[::-1], lattices[:1]))
    tags = np.ones(bs, dtype=np.uint8)
    tags[-1] = 0  # Padding must not veto the batch.
    keys = np.full((2, len(pool)), -1, np.int32)
    chains = np.full((2, bs, SLOTS), -1, np.int32)
    for b, row in enumerate(rows[:-1]):
        for rank, (key, chain) in enumerate(two_matches(streams[row - 1], width)):
            keys[rank, row] = key
            chains[rank, b] = chain
    # Scratch zero is deliberately nonempty. Neither search nor apply owns this row.
    reserved = [514, 213]
    keys[:, 0] = reserved
    clean = np.full_like(keys, -1)
    clean[:, 0] = reserved

    if device == "cuda":
        import torch
        from sglang.kernels.ops.speculative import dflash

        tensor = lambda x: torch.from_numpy(x).cuda()
        host = lambda x: x.cpu().numpy()
        search = dflash._lookup_tile
        substitute = dflash.substitute_lookup
    else:
        from lookup_cpu import Kernels, Launch, Tensor, load

        kernels = Kernels()
        tensor = lambda x: x.copy().view(Tensor)
        host = np.asarray
        search = Launch(kernels, "_lookup_tile")
        substitute = kernels.substitute_lookup

    ring, reqs, positions, lattice, best = [
        tensor(x) for x in (pool, rows, pos, scores, clean)
    ]
    anchors = positions[:, 0]
    grid = (bs, (width + 127) // 128)
    search[grid](ring, reqs, anchors, best, anchors.stride(0), width, 128)
    np.testing.assert_array_equal(host(best)[0], keys[0])
    np.testing.assert_array_equal(host(best)[1], clean[1])
    search[grid](ring, reqs, anchors, best[1], anchors.stride(0), width, 128, best)
    np.testing.assert_array_equal(host(best), keys)

    lengths = keys[:, rows] // width
    outputs = []
    for options in policies:
        best = tensor(clean)
        out = tensor(walk)
        limits = tuple(
            options.get(k, default)
            for k, default in (
                ("fork_max", 0.95),
                ("fork_agree", 0.999),
                ("fork_split", 0.5),
            )
        )
        equal = len(set(limits)) == 1
        if equal:
            # The inactive plane may contain stale values. Clear it without any read.
            best[1, 1:] = 77
        if device == "cpu":
            kernels.launches.clear()

            def checked_load(ptr, *args, **kwargs):
                if equal and np.shares_memory(ptr.array, best):
                    assert np.all(np.asarray(ptr.index) < len(pool)), (
                        "identity read second key"
                    )
                return load(ptr, *args, **kwargs)

            kernels.language.load = checked_load
        substitute(ring, reqs, anchors, best, out, tensor(tags), lattice, **options)
        if device == "cpu":
            kernels.language.load = load
            assert kernels.launches == ["_lookup_tile"] * (1 if equal else 2) + [
                "_apply_lookup"
            ]
        wanted = union_reference(
            lengths[0],
            chains[0],
            walk,
            scores,
            second_m=lengths[1],
            second_chain=chains[1],
            **options,
        )
        if equal:
            old = union_reference(lengths[0], chains[0], walk, scores, **options)
            np.testing.assert_array_equal(wanted, old)
        np.testing.assert_array_equal(host(best), clean)
        np.testing.assert_array_equal(host(out), wanted)
        outputs.append(host(out)[:-1][::-1].copy())
    if veto:
        # A real row requiring sparse verification vetoes the batch but still clears the keys.
        tags[0] = 2
        out = tensor(walk)
        substitute(ring, reqs, anchors, best, out, tensor(tags), lattice)
        np.testing.assert_array_equal(host(out), walk)
        np.testing.assert_array_equal(host(best), clean)
    np.testing.assert_array_equal(host(ring), pool)
    return outputs


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_second_search_random_and_wrap(device):
    rng = np.random.default_rng(718)
    width = 512
    streams = histories(width)
    # Same 16-token suffix in three different tiles, with distinct continuations.
    marker = list(range(100, 116))
    streams.append(
        marker + [88] * 160 + marker + [89] * 160 + marker + [90] * 40 + marker
    )
    # A match just outside the ring must not displace the only visible shorter runner-up.
    streams.append(marker + [45] * width + marker[-10:] + [88] + marker + [99] + marker)
    streams.extend(([-1] * 520, [1, -1, 3, 4] * 300, [0, 1, 2] * 400))
    for _ in range(80):
        stream = rng.integers(-1, 9, size=rng.integers(20, width * 3)).tolist()
        for _ in range(3):
            n = int(rng.integers(3, 18))
            at = int(rng.integers(len(stream) - n + 1))
            stream.extend(stream[at : at + n])
        streams.append(stream)
    bs = len(streams)
    walk = rng.integers(10, 99, size=(bs, SLOTS))
    scores = rng.normal(0, 3, (bs, SLOTS, 4, 4)).astype(np.float32)
    for b, stream in enumerate(streams):
        _, chain = two_matches(stream, width)[0]
        a = b % (SLOTS + 1)
        walk[b, :a] = chain[:a]
    check_consensus_batch(
        device,
        streams,
        width,
        walk,
        scores,
        [
            {},
            {"fork_agree": 0.95, "fork_split": 0.95},
            {"fork_max": 0.0, "fork_agree": 0.0, "fork_split": 0.0},
        ],
        veto=True,
    )


def consensus_cases():
    streams, proposals, lattices, labels = [], [], [], []
    kinds = ("unique", "shorter", "invalid", "through", "all", "at", "before")
    for m, a in ((3, 1), (4, 0), (3, 2), (4, 1), (5, 0), (12, 3)):
        marker = list(range(100, 100 + m))
        for kind in kinds:
            if kind == "before" and not a:
                continue
            split = kind in ("at", "before")
            cutoff = 0.5 if split else (0.999 if kind in ("through", "all") else 0.95)
            chain = list(range(200, 200 + SLOTS))
            other = chain.copy()
            if kind == "through":
                other[a + 1] = 600
            elif split:
                other[a - (kind == "before")] = 600
            elif kind == "invalid":
                other[-1] = -1
            prefix = []
            if kind not in ("unique", "shorter"):
                # Even when the second continuation is invalid, an older valid one exists.
                prefix = [71] + marker + chain
            if kind != "unique":
                prefix += [72] + (marker[1:] if kind == "shorter" else marker) + other
            stream = prefix + [73] + marker + chain + [74] + marker
            walk = chain[:a] + [900] * (SLOTS - a)
            # Adjacent FP32 logits straddle the desired FP64 probability for K=4.
            gap = np.float32(np.log(3 * cutoff / (1 - cutoff)))

            def probability(x):
                return 1.0 / (1.0 + 3.0 * np.exp(-np.float64(x)))

            while probability(gap) >= cutoff:
                gap = np.nextafter(gap, np.float32(-np.inf))
            while probability(np.nextafter(gap, np.float32(np.inf))) < cutoff:
                gap = np.nextafter(gap, np.float32(np.inf))
            for below, x in (
                (True, gap),
                (False, np.nextafter(gap, np.float32(np.inf))),
            ):
                assert (probability(x) < cutoff) == below
                scores = np.full((SLOTS, 4, 4), -np.inf, dtype=np.float32)
                scores[..., 0] = 0
                scores[a] = 0
                scores[a, :, 0] = x
                # In the long-match cases the armed gate independently wins even on a split.
                if m >= 12:
                    scores[0] = 0
                streams.append(stream)
                proposals.append(walk)
                lattices.append(scores)
                labels.append((m, a, kind, below, chain))
    return streams, np.array(proposals), np.stack(lattices), labels


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_consensus_cutoffs(device):
    streams, walk, scores, labels = consensus_cases()
    policies = [
        {},
        {"fork_split": 0.0},
        {"fork_max": 0.0},
        {"fork_agree": 0.95, "fork_split": 0.95},
    ]
    baseline, veto_split, zero_fallback, identity = check_consensus_batch(
        device, streams, 128, walk, scores, policies
    )
    p = walk_probabilities(scores)
    for b, (m, a, kind, below, chain) in enumerate(labels):
        active = m + a >= 5
        armed = m >= 12
        fallback = kind in ("unique", "shorter", "invalid")
        for result, take in (
            (baseline, below),
            (veto_split, below and kind not in ("at", "before")),
            (zero_fallback, below and not fallback),
            (identity, p[b, a] < 0.95),
        ):
            np.testing.assert_array_equal(
                result[b], chain if armed or (active and take) else walk[b]
            )
