"""CPU test of the prefix cache's record of rows without draft context (tree wt-pl9r).

    docker exec okc-serve env PYTHONPATH=/work/serving/wt-pl9r/python python3 /work/serving/research/b94/radix_draft_test.py
Exercises TreeNode.no_draft through insert, node splits (by a diverging match and by a prefix re-insert) and
RadixCache.lacks_draft, against a brute-force model that keeps one flag per (path, row).
"""
import random
from array import array

from sglang.srt.mem_cache import radix_cache
from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey

random.seed(7)
tree = RadixCache.create_simulated()
assert radix_cache.tracks_draft_rows, "a plain RadixCache with page size 1 must track"
# Brute force: flags[tuple(tokens[:i+1])] = True when row i of that path holds no draft context.
flags = {}


def insert(tokens, draft_from):
    """Insert a sequence the way _insert_cache does and mark its new rows below draft_from."""
    key = RadixKey(array("q", tokens))
    result = tree.insert(InsertParams(key=key, value=None))
    if result.prefix_len < len(tokens):
        result.last_device_node.no_draft = min(max(draft_from - result.prefix_len, 0), len(tokens) - result.prefix_len)
    for i in range(result.prefix_len, len(tokens)):
        flags[tuple(tokens[: i + 1])] = i < draft_from
    return result.prefix_len


def check(tokens, start):
    """Match a sequence and compare lacks_draft over [start, matched) with the brute-force flags."""
    res = tree.match_prefix(MatchPrefixParams(key=RadixKey(array("q", tokens))))
    matched = res.device_prefix_len
    want = any(flags[tuple(tokens[: i + 1])] for i in range(max(start, 0), matched))
    got = matched > max(start, 0) and tree.lacks_draft(res.last_device_node, start=max(start, 0), end=matched)
    assert got == want, (len(tokens), start, matched, got, want)
    return matched, got


# 1. the worked example
base = list(range(1000, 1100))
insert(base, 60)
assert check(base[:40] + [5, 6, 7], 10) == (40, True)      # splits the node at 40
assert check(base[:40] + [5, 6, 7], 40) == (40, False)
insert(base + list(range(2000, 2030)), 0)
assert check(base + list(range(2000, 2030)), 70) == (130, False)
assert check(base + list(range(2000, 2030)), 50) == (130, True)
# 2. random sequences sharing prefixes, random draft_from, random matches and prefix re-inserts
seqs = [base]
checks = hits = 0
for step in range(4000):
    src = random.choice(seqs)
    cut = random.randint(0, len(src))
    if random.random() < 0.45:
        new = src[:cut] + [random.randint(1, 5) for _ in range(random.randint(1, 60))]
        insert(new, random.choice([0, 0, random.randint(0, len(new) + 5)]))
        seqs.append(new)
    elif random.random() < 0.2:
        tree.insert(InsertParams(key=RadixKey(array("q", src[:cut])), value=None))  # topology only, like split_prompt
    else:
        probe = src[:cut] + [random.randint(1, 5) for _ in range(random.randint(0, 5))]
        matched, got = check(probe, random.randint(-3, len(probe)))
        checks += 1
        hits += got
print(f"radix draft-row record: {checks} random checks agree with brute force ({hits} with rows lacking draft context), {len(seqs)} sequences")
