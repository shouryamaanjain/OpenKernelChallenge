"""Guard added after review R2 (Claude): a chain that would copy a -1 ring slot (never written, or seeded from an
out-of-vocabulary id) must leave the stock walk's proposal untouched; a valid chain is still substituted."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA only", allow_module_level=True)

SLOTS = 7


def run(ring_row, end, width=512, n_min=12, conf_max=1.0, scores=None):
    from sglang.kernels.ops.speculative import dflash

    pool = torch.full((2, width), -1, dtype=torch.int32, device="cuda")
    pool[1, : len(ring_row)] = torch.tensor(ring_row, dtype=torch.int32)
    rows = torch.tensor([1], device="cuda")
    positions = torch.full((1, SLOTS + 1), end, device="cuda")
    best = pool.new_full((2,), -1)
    walk = torch.arange(900, 900 + SLOTS, device="cuda").view(1, SLOTS)
    out = walk.clone()
    greedy = torch.ones(1, dtype=torch.uint8, device="cuda")
    if scores is None:
        scores = torch.full((1, SLOTS, 1, 1), float("nan"), device="cuda")
    dflash.substitute_lookup(pool, rows, positions[:, 0], best, out, greedy, scores, n_min, conf_max=conf_max)
    assert int(best[1]) == -1
    return out.cpu().numpy()[0], walk.cpu().numpy()[0]


def text(prefix_len=40, seed=1):
    rng = np.random.default_rng(seed)
    body = rng.integers(1000, 30000, size=prefix_len).tolist()
    marker = list(range(100, 116))          # 16 unique tokens
    cont = list(range(200, 200 + SLOTS))    # what followed the first occurrence
    return body + marker + cont + rng.integers(1000, 30000, size=30).tolist() + marker, cont


def test_valid_chain_is_substituted():
    ring, cont = text()
    out, walk = run(ring, len(ring) - 1)
    np.testing.assert_array_equal(out, cont)


@pytest.mark.parametrize("bad_slot", range(SLOTS))
def test_negative_id_keeps_the_walk(bad_slot):
    ring, cont = text()
    first = ring.index(100) + 16
    ring[first + bad_slot] = -1             # an out-of-vocabulary id as seeded, or a slot never written
    out, walk = run(ring, len(ring) - 1)
    np.testing.assert_array_equal(out, walk)


def test_unwritten_tail_keeps_the_walk():
    # the match's continuation runs into ring slots that were never written (-1 from the allocation fill)
    rng = np.random.default_rng(3)
    marker = list(range(100, 116))
    ring = rng.integers(1000, 30000, size=20).tolist() + marker + [200, 201] + [-1] * 10 + marker
    out, walk = run(ring, len(ring) - 1)
    np.testing.assert_array_equal(out, walk)


def test_seed_sanitiser_expression():
    # the worker's host-side expression: ids outside [0, vocab) become -1 before narrowing to int32
    vocab = 202048
    src = torch.tensor([0, 5, vocab - 1, vocab, -7, 2**31 + 5, 2**40], dtype=torch.int64)
    got = src.masked_fill((src < 0) | (src >= vocab), -1).int().tolist()
    assert got == [0, 5, vocab - 1, -1, -1, -1, -1]


def _info(**kw):
    from types import SimpleNamespace

    base = dict(
        is_all_greedy=True,
        has_custom_logit_processor=False,
        acc_linear_penalties=None,
        acc_additive_penalties=None,
        acc_scaling_penalties=None,
        penalizer_orchestrator=None,
        grammar_mask=None,
        logit_bias=None,
        sampling_mask_batch_indices=None,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def test_plain_greedy_predicate():
    # review R2, finding 1: any history-dependent logit adjustment must veto the lookup
    from types import SimpleNamespace
    from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

    w = object.__new__(DFlashWorkerV2)
    req = lambda stop=(), regex=(), reasoning=False, session=None: SimpleNamespace(
        sampling_params=SimpleNamespace(stop_strs=list(stop), stop_regex_strs=list(regex)),
        require_reasoning=reasoning,
        session=session,
    )
    plain = lambda info, grammar=False, reqs=None, self_opened=None: DFlashWorkerV2._lookup_plain(
        w,
        SimpleNamespace(
            sampling_info=info,
            has_grammar=grammar,
            reqs=reqs or [req(), req()],
            model_config=SimpleNamespace(self_opened_think_start_ids=self_opened),
        ),
    )
    assert plain(None) and plain(_info())
    # review R3: stop strings / regexes are matched once per committed block; materialised penalties
    assert not plain(_info(), reqs=[req(), req(stop=["B"])])
    assert not plain(None, reqs=[req(regex=["a+"])])
    # review R4-R6: reasoning-token usage is block-dependent metadata (stock's own count moves with the block
    # boundaries); it is NOT vetoed, so chat requests (require_reasoning under the default muse parser) keep the lookup
    assert plain(_info(), reqs=[req(reasoning=True), req()])
    # review R5: a session's next prompt reuses the raw committed ids (incl. tokens accepted after EOS)
    assert not plain(_info(), reqs=[req(), req(session=object())])
    assert plain(_info(), self_opened=[7, 8]) and plain(_info(), self_opened=None)
    # a batch without a model config (never the scheduler's) must not raise
    assert DFlashWorkerV2._lookup_plain(
        w, SimpleNamespace(sampling_info=None, has_grammar=False, reqs=[], model_config=None)
    )
    assert not plain(_info(acc_additive_penalties=torch.zeros(1)))
    assert not plain(_info(acc_scaling_penalties=torch.zeros(1)))
    assert not plain(_info(), grammar=True)
    assert not plain(_info(is_all_greedy=False))
    assert not plain(_info(has_custom_logit_processor=True))
    assert not plain(_info(acc_linear_penalties=torch.zeros(1)))
    assert not plain(_info(penalizer_orchestrator=SimpleNamespace(is_required=True)))
    assert plain(_info(penalizer_orchestrator=SimpleNamespace(is_required=False)))
    assert not plain(_info(grammar_mask=torch.zeros(1)))
    assert not plain(_info(logit_bias=torch.zeros(1)))
    assert not plain(_info(sampling_mask_batch_indices=torch.zeros(1)))


@pytest.mark.parametrize("sampling_enabled", [True, False])
def test_staging_veto_tags(sampling_enabled):
    # tag 1 = substitution allowed; 2 = greedy for the stock walk but vetoed for the lookup; 0 = sampled row
    from types import SimpleNamespace
    from sglang.srt.speculative.dflash_worker_v2 import _LookupSelectorDraftSampler

    model = SimpleNamespace(candidate_selector=SimpleNamespace(top_k=2))
    s = _LookupSelectorDraftSampler(
        draft_model=model, block_size=8, device="cuda", max_bs=4, sampling_enabled=sampling_enabled
    )
    info = _info(
        temperatures=torch.ones(3, 1, device="cuda"), top_ks=torch.ones(3, dtype=torch.int64, device="cuda")
    )
    assert s.lookup_plain is True
    s.stage_sampling_params(bs=3, sampling_info=info)
    assert s.greedy_mask[:3].tolist() == [1, 1, 1]
    s.lookup_plain = False                      # e.g. a custom logit processor in the batch
    s.stage_sampling_params(bs=3, sampling_info=info)
    assert s.greedy_mask[:3].tolist() == [2, 2, 2]
    s.lookup_plain = True
    if sampling_enabled:
        info.is_all_greedy = False
        info.top_ks = torch.tensor([1, 40, 1], device="cuda")
        s.stage_sampling_params(bs=3, sampling_info=info)
        assert s.greedy_mask[:3].tolist() == [2, 0, 2]
