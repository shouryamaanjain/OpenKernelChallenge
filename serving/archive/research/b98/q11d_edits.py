#!/usr/bin/env python3
"""PL9q11d = PL9q11c + the audit's L5 and L6 (research/b90/AUDIT-PL9q12.md), dflash.py only:
L5: project_target_hidden passes already-projected rows through only after shard_projection() handed the projection
    out (flag _shard_projects), not on the width test alone: a target that never asks for the projection keeps stock's
    "feature dim mismatch" error for rows of the projected width.
L6: the gather cap's comment states what holds for every target.
    q11d_edits.py TREE"""
import sys

EDITS = [
    ("""        self._fc_gatherer: Optional[MultimemAllGatherer] = None
""",
     """        self._fc_gatherer: Optional[MultimemAllGatherer] = None
        self._shard_projects = False
"""),
    ("""        if (
            self._fc_gatherer is not None
            and self.num_context_features != 1
            and target_hidden.shape[-1] == self.fc.out_features
        ):""",
     """        if self._shard_projects and target_hidden.shape[-1] == self.fc.out_features:"""),
    ("""        if self._fc_gatherer is None or self.num_context_features == 1:
            return None
        return lambda target_hidden: self.hidden_norm(self.fc(target_hidden))""",
     """        if self._fc_gatherer is None or self.num_context_features == 1:
            return None
        self._shard_projects = True
        return lambda target_hidden: self.hidden_norm(self.fc(target_hidden))"""),
    ("""            # Non-SP rows only (< 4,096 or decode; SP passes gather projected rows). The cap
            # is arbitrary; more rows take the NCCL path, same values.""",
     """            # Rows an SP pass did not project; the cap is arbitrary, larger gathers take the
            # NCCL path (same values)."""),
]


def apply(text):
    for old, new in EDITS:
        assert text.count(old) == 1, old[:70]
        text = text.replace(old, new)
    return text


if __name__ == "__main__":
    path = f"{sys.argv[1].rstrip('/')}/python/sglang/srt/models/dflash.py"
    fixed = apply(open(path).read())
    open(path, "w").write(fixed)
    print("PL9q11d edits applied")
