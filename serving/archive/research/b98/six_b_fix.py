#!/usr/bin/env python3
"""6b fix (delta audit, research/b90/AUDIT-PL9q11-delta.md): the pass-through of already-projected rows in
DFlashDraftModel.project_target_hidden must not fire for a drafter with ONE context feature (its raw rows have the
projected width; shard_projection() returns None for it).   six_b_fix.py TREE"""
import sys

OLD = """            self._fc_gatherer is not None
            and target_hidden.shape[-1] == self.fc.out_features
        ):"""
NEW = """            self._fc_gatherer is not None
            and self.num_context_features != 1
            and target_hidden.shape[-1] == self.fc.out_features
        ):"""


def apply(text):
    assert text.count(OLD) == 1, "expected 6b's pass-through condition once"
    return text.replace(OLD, NEW)


if __name__ == "__main__":
    path = f"{sys.argv[1].rstrip('/')}/python/sglang/srt/models/dflash.py"
    fixed = apply(open(path).read())
    open(path, "w").write(fixed)
    print("6b fix applied")
