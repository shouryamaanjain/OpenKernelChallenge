"""offset in the message (anchor - latest <start> at or before it) as an extra signal; and per-row view of where
(ii)'s remaining errors sit by offset. Also the periodic-match class (dist < 7)."""
import numpy as np, common as C, seqeval as E
from families import run, ii, live, CLS, C_gate, fork_cons  # noqa  (re-runs families' prep only)
