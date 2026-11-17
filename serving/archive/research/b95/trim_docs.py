#!/usr/bin/env python3
"""Condense multi-line docstrings / comment blocks of a PL9q tree (patch room under the 400,000 B limit).
    trim_docs.py TREE [--check REFERENCE_TREE]
Only prose changes: --check compares every touched file's AST (docstrings removed) with the reference tree's."""
import ast
import sys

TRIMS = [
    ("python/sglang/srt/layers/muse_spark/muse_spark_expert_replicas.py",
     '''With rank-local experts a decode layer waits for the rank with the most routed
experts (each is a pass over its weights). Every rank keeps a few rows after its
own experts, filled once at the layer's first lending pass with copies of other
ranks' experts; the expert kernel moves a routed expert to its copy's rank when
that leaves that rank computing fewer experts than the owner did.
The experts are chosen by simulating that rule on decode-shaped steps cut from
the pass's own routing, in integers: the same table on every rank. Every route
is still computed once, by the same kernel on the same weights; only the rank
whose partial sum it joins changes.
''',
     '''A decode layer waits for the rank with the most routed experts. Every rank keeps
a few rows after its own experts, filled at the layer's first lending pass with
copies of other ranks' experts; the expert kernel moves a routed expert to its
copy's rank when that leaves it fewer experts than the owner had. The choice
simulates that rule on the pass's own routing, in integers: the same table on
every rank. Every route is still computed once, by the same kernel on the same
weights; only the rank whose partial sum it joins changes.
'''),
    ("python/sglang/srt/layers/muse_spark/muse_spark_expert_replicas.py",
     '''    Greedy, in integers so every rank derives the same table: each round runs the
    kernel's rule with the replicas so far on decode-shaped steps cut from the pass,
    credits each expert with the steps where it keeps its owner the busiest rank
    (weighted inversely to the batch size's mean busiest count) and replicates the
    most credited. Hosts are dealt in turn, skipping the owner and full ranks.
''',
     '''    Greedy, in integers so every rank derives the same table: each round runs the
    kernel's rule on decode-shaped steps cut from the pass and replicates the expert
    that most often keeps its owner the busiest rank (steps weighted inversely to
    their batch size's mean busiest count). Hosts in turn, skipping owner and full ranks.
'''),
    ("python/sglang/srt/layers/muse_spark/muse_spark_expert_lending.py",
     '''A large SP prefill pass waits for the rank its routing loads most. Every rank holds a
layer's routes before its experts run, so the busiest ranks lend packed experts to the
idlest for this layer only: the borrower copies the expert's weights out of its owner's
tables and the expert's routes are split between them by row index. Every route is still
computed once, by the same kernel on the same weights; the plan comes from the pass's
own route counts, identical on every rank.
''',
     '''A large SP pass waits for the rank its routing loads most, so for one layer the busiest
ranks lend packed experts to the idlest: the borrower copies the expert's weights out of
its owner's tables, and the expert's routes are split between them by row index. Every
route is still computed once, by the same kernel on the same weights; the plan comes
from the pass's own route counts, identical on every rank.
'''),
    ("python/sglang/srt/layers/layernorm_sp.py",
     '''# A shard of the warm-up's large messages: 2,048 rows of 8,192 bf16, an SP shard of a
# 16,384-row chunk on 8 ranks. Arbitrary beyond being large-message sized.''',
     '''# The warm-up's large message: an SP shard of a 16,384-row chunk on 8 ranks. Arbitrary.'''),
    ("python/sglang/srt/layers/layernorm_sp.py",
     '''    """Create the TP group's NCCL communicator at load and run the eager all-gather
    and reduce-scatter, and the all-reduce, at a small and at a large message size:
    NCCL connects a protocol at its first use, which is otherwise inside the first
    prefill of that size."""''',
     '''    """Create the TP group's NCCL communicator at load and run the eager collectives
    at a small and a large message size: NCCL connects a protocol at its first use,
    otherwise inside the first prefill of that size."""'''),
    ("python/sglang/srt/environ.py",
     '''    # Split the unquantized DFLASH draft fc over the draft TP ranks (ColumnParallelLinear) and
    # multicast all-gather the slices (MultimemAllGatherer, NCCL fallback).''',
     '''    # Split the unquantized DFLASH draft fc over the draft TP ranks and all-gather the slices.'''),
]


def code(path):
    tree = ast.parse(open(path).read())
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                node.body = node.body[1:] or [ast.Pass()]
    return ast.dump(tree)


def main():
    tree = sys.argv[1].rstrip("/")
    saved = 0
    for rel, old, new in TRIMS:
        path = f"{tree}/{rel}"
        text = open(path).read()
        if text.count(new) == 1 and old not in text:
            continue  # applied already
        assert text.count(old) == 1, (rel, old[:50], text.count(old))
        open(path, "w").write(text.replace(old, new))
        saved += len(old) - len(new)
    print(f"saved {saved} B")
    if "--check" in sys.argv:
        ref = sys.argv[sys.argv.index("--check") + 1].rstrip("/")
        for rel in sorted({t[0] for t in TRIMS}):
            print(rel, "code unchanged:", code(f"{tree}/{rel}") == code(f"{ref}/{rel}"))


if __name__ == "__main__":
    main()
