"""Check the prompt-lookup kernel against a plain Python reference (run in okc-serve):
    PYTHONPATH=/work/serving/wt-lookup/python python /work/serving/rig/tests/test_prompt_lookup.py
"""
import random

import torch

from sglang.kernels.ops.speculative.prompt_lookup import prompt_lookup_extend

KMAX = 16


def reference(hist, chain, n, window, num_given, min_match):
    """hist: dict position -> token for the valid window; chain: list (block)."""
    block = len(chain)
    begin = max(n - (window - block), 0)

    def known(i):
        if i < num_given:
            return chain[num_given - 1 - i]
        pos = n - 1 - (i - num_given)
        return hist[pos] if pos >= begin else -1

    best = -1
    for j in range(begin, n):
        if hist[j] != known(0):
            continue
        length = 1
        while length < KMAX and j - length >= begin and hist[j - length] == known(length):
            length += 1
        if length >= min_match:
            best = max(best, (length << 32) | j)
    out = list(chain)
    if best >= 0:
        end = best & 0xFFFFFFFF
        for k in range(num_given, block):
            pos = end + 1 + (k - num_given)
            out[k] = hist[pos] if pos < n else out[pos - n]
    return out, best


def run_case(rng, *, window, block, num_given, min_match, bs, vocab, max_len, rows=40):
    table = torch.full((rows, window), -7, dtype=torch.int64)
    req = rng.sample(range(rows), bs)
    lens, chains, hists = [], [], []
    for r in req:
        n = rng.randint(0, max_len)
        # repetitive stream so that matches of every length occur
        base = [rng.randrange(vocab) for _ in range(rng.randint(3, 40))]
        stream = []
        while len(stream) < n + block:
            if rng.random() < 0.3:
                stream.append(rng.randrange(vocab))
            else:
                stream.extend(base[: rng.randint(1, len(base))])
        stream = stream[: n + block]
        begin = max(n - (window - block), 0)
        hist = {p: stream[p] for p in range(begin, n)}
        for p, t in hist.items():
            table[r, p % window] = t
        chain = stream[n : n + num_given] + [rng.randrange(vocab) + vocab for _ in range(block - num_given)]
        lens.append(n)
        chains.append(chain)
        hists.append(hist)
    history = table.cuda()
    block_tokens = torch.tensor(chains, dtype=torch.int64, device="cuda")
    matches = torch.empty(bs, dtype=torch.int64, device="cuda")
    prompt_lookup_extend(
        history=history,
        req_pool_indices=torch.tensor(req, dtype=torch.int64, device="cuda"),
        prefix_lens=torch.tensor(lens, dtype=torch.int64, device="cuda"),
        block_tokens=block_tokens,
        matches=matches,
        num_given=num_given,
        min_match=min_match,
    )
    got_blocks, got_matches, got_hist = block_tokens.cpu().tolist(), matches.cpu().tolist(), history.cpu()
    hits = 0
    for i, r in enumerate(req):
        want, best = reference(hists[i], chains[i], lens[i], window, num_given, min_match)
        assert got_matches[i] == best, (i, got_matches[i], best)
        assert got_blocks[i] == want, (i, got_blocks[i], want)
        hits += best >= 0
        # the block is recorded at its positions; older columns of the valid window are intact
        for k in range(block):
            assert got_hist[r, (lens[i] + k) % window] == want[k]
        for p, t in hists[i].items():
            if (p % window) not in {(lens[i] + k) % window for k in range(block)}:
                assert got_hist[r, p % window] == t
    return hits


def main():
    rng = random.Random(0)
    total = hits = 0
    for case in range(400):
        window = rng.choice([64, 256, 4096])
        block = rng.choice([8, 9, 12, 16, 24])
        num_given = rng.choice([1, 4, 8, block]) if block >= 8 else 1
        num_given = min(num_given, block)
        bs = rng.randint(1, 32)
        hits += run_case(
            rng, window=window, block=block, num_given=num_given, min_match=rng.choice([1, 3, 5, 8, 16]),
            bs=bs, vocab=rng.choice([3, 50, 5000]), max_len=rng.choice([10, 200, 3 * window]),
        )
        total += bs
    print(f"ok: {total} rows over 400 cases, {hits} with a match")
    # A larger, realistic shape: 32 requests, 65536-token window, long histories.
    hits = run_case(rng, window=1 << 16, block=16, num_given=8, min_match=3, bs=32, vocab=200000,
                    max_len=120000, rows=48)
    print(f"ok: large case, {hits} of 32 rows with a match")


if __name__ == "__main__":
    main()
