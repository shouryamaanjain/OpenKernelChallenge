"""Batch 42 job 2: the `/generate` contract gate with C-speed token-id checks against the current one (CPU only).

    docker exec -e CUDA_VISIBLE_DEVICES= okc-serve nice -n 19 /opt/sglang/bin/python -I \
        /work/serving/research/b42/api/test_contract_fastpath.py [--cases 30000] [--route]

old = wt-b's srt/entrypoints/api_contract.py, new = research/b42/api/tree/.../api_contract.py; both drive wt-b's
generated decoder (sglang.api.v1.api_types). For every fuzzed body the two must return the same thing: None, or
the same error text. Bodies are fuzzed as Python values and also round-tripped through orjson (what the server's
ORJSONRequest hands the gate). Checks that the new gate leaves the body unmodified. Then a timing table at
10K / 40K / 80K ids (best of 15). --route also runs the repository's own route test
(test/registered/unit/entrypoints/test_generate_api_contract.py) with the new gate patched in.
"""
import argparse
import copy
import enum
import importlib.util
import random
import sys
import time

sys.path.insert(0, "/work/serving/wt-b/python")

import orjson  # noqa: E402

OLD = "/work/serving/wt-b/python/sglang/srt/entrypoints/api_contract.py"
NEW = "/work/serving/research/b42/api/tree/python/sglang/srt/entrypoints/api_contract.py"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Color(enum.IntEnum):  # an int subclass a JSON parser never yields; the decoder accepts it
    RED = 7


BAD_SCALARS = [True, False, 1.0, -0.5, 1e300, float("nan"), "7", "", None, {}, {"a": 1}, [1], [], Color.RED]
GOOD_INTS = [0, 1, -1, 7, 2**31, -(2**31), 2**63 - 1, -(2**63), 2**63, 2**64 - 1, 2**80]


def rand_ids(rng, n):
    return [rng.choice(GOOD_INTS) if rng.random() < 0.05 else rng.randrange(-5, 202048) for _ in range(n)]


def fuzz_input_ids(rng):
    kind = rng.randrange(12)
    n = rng.choice([0, 1, 2, 3, 17, 100, 1000])
    if kind == 0:
        return rand_ids(rng, n)
    if kind == 1:  # one bad element at a random position (or first)
        ids = rand_ids(rng, max(n, 1))
        ids[rng.randrange(len(ids)) if rng.random() < 0.7 else 0] = rng.choice(BAD_SCALARS)
        return ids
    if kind == 2:  # batch of valid rows (some empty)
        return [rand_ids(rng, rng.choice([0, 1, 5, 50])) for _ in range(rng.randrange(1, 5))]
    if kind == 3:  # batch with one bad element in one row
        rows = [rand_ids(rng, rng.choice([1, 5, 50])) for _ in range(rng.randrange(1, 5))]
        r = rng.randrange(len(rows))
        rows[r][rng.randrange(len(rows[r]))] = rng.choice(BAD_SCALARS)
        return rows
    if kind == 4:  # batch with a non-list row
        rows = [rand_ids(rng, 3) for _ in range(rng.randrange(1, 4))]
        rows.insert(rng.randrange(len(rows) + 1), rng.choice([5, "x", None, True, 1.5, {}]))
        return rows
    if kind == 5:  # flat then nested (mixed shapes)
        return rand_ids(rng, 3) + [rand_ids(rng, 2)]
    if kind == 6:  # nested first, then a scalar
        return [rand_ids(rng, 2), 4]
    if kind == 7:  # first element bad, rest fine
        return [rng.choice(BAD_SCALARS)] + rand_ids(rng, n)
    if kind == 8:  # not a list at all
        return rng.choice([5, "1,2,3", None, True, 2.5, {"ids": [1]}, (1, 2)])
    if kind == 9:  # three levels
        return [[rand_ids(rng, 2)]]
    if kind == 10:  # all bools / all floats
        return [rng.choice([True, False]) for _ in range(max(n, 1))] if rng.random() < 0.5 else [float(i) for i in range(max(n, 1))]
    return [Color.RED] * max(n, 1)  # int subclass: accepted by the decoder, not by the fast path


OTHER_FIELDS = [
    ("rid", ["r1", ["a", "b"], 5, None]),
    ("text", [None, "hi", 3]),
    ("stream", [False, True, "yes", None]),
    ("sampling_params", [{"max_new_tokens": 8, "temperature": 0.0}, {"max_new_tokens": "8"}, {"bogus_key": 1}, None]),
    ("return_logprob", [False, 1]),
    ("custom_labels", [{"a": "b"}, {"a": 1}]),
    ("unknown_key_xyz", [1]),
]


def fuzz_body(rng):
    items = [("input_ids", fuzz_input_ids(rng))]
    for key, values in OTHER_FIELDS:
        if rng.random() < 0.35:
            items.append((key, rng.choice(values)))
    rng.shuffle(items)  # the first error in key order is the reported one
    return dict(items)


def orjson_roundtrip(body):
    try:
        return orjson.loads(orjson.dumps(body, option=orjson.OPT_PASSTHROUGH_SUBCLASS))
    except (orjson.JSONEncodeError, TypeError):
        return None  # NaN / huge ints / tuples / subclasses: not a JSON body, skip the parsed form


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--route", action="store_true")
    args = ap.parse_args()
    old = load(OLD, "contract_old")
    new = load(NEW, "contract_new")
    rng = random.Random(args.seed)
    n = same = rejected = 0
    mismatches = []
    for _ in range(args.cases):
        raw = fuzz_body(rng)
        for body in (raw, orjson_roundtrip(raw)):
            if body is None:
                continue
            before = copy.deepcopy(body)
            ids_obj = body.get("input_ids")
            a = old.generate_contract_error(body)
            b = new.generate_contract_error(body)
            n += 1
            unchanged = body == before or before != before  # NaN makes a value unequal to itself
            if a == b and unchanged and body.get("input_ids") is ids_obj:
                same += 1
                rejected += a is not None
            elif len(mismatches) < 10:
                mismatches.append((repr(body)[:200], a, b, unchanged))
    print(f"fuzz: {n} bodies ({args.cases} generated, Python and orjson-parsed forms), {rejected} rejected by both, "
          f"identical verdict and error text in {same}/{n}")
    for m in mismatches:
        print("  MISMATCH", m)

    print("timing (best of 15, per call):")
    print(f"  {'body':34s} {'old ms':>8s} {'new ms':>8s} {'saved ms':>9s}")
    for label, ids in (("10K ids", list(range(10000))), ("40K ids", list(range(40000))),
                       ("80K ids", list(range(80000))), ("8 x 10K ids (batch)", [list(range(10000))] * 8)):
        body = orjson.loads(orjson.dumps({"input_ids": ids, "sampling_params": {"max_new_tokens": 220, "temperature": 0.0},
                                          "stream": False, "rid": "x"}))
        t = {}
        for name, mod in (("old", old), ("new", new)):
            best = float("inf")
            for _ in range(15):
                t0 = time.perf_counter()
                mod.generate_contract_error(body)
                best = min(best, time.perf_counter() - t0)
            t[name] = best * 1e3
        print(f"  {label:34s} {t['old']:8.2f} {t['new']:8.2f} {t['old'] - t['new']:9.2f}")

    if args.route:
        import unittest

        from sglang.srt.entrypoints import api_contract, http_server

        api_contract.generate_contract_error = new.generate_contract_error
        http_server.generate_contract_error = new.generate_contract_error
        sys.path.insert(0, "/work/serving/wt-b/test/registered/unit/entrypoints")
        import test_generate_api_contract as t

        result = unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromModule(t))
        print("route test with the new gate:", "OK" if result.wasSuccessful() else "FAILED")
    sys.exit(0 if same == n else 1)


if __name__ == "__main__":
    main()
