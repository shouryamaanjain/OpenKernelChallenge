#!/usr/bin/env python3
"""Change 3 of PL9q11 (lead's addendum): the SP pass bound _PASS_BYTES_PER_ROW lowered to the value the replays chose,
its comment's measurement updated.   change3.py TREE KIB "second comment line (after '# ')" """
import sys

path = f"{sys.argv[1].rstrip('/')}/python/sglang/srt/layers/layernorm_sp.py"
old = """# GPU bytes an eager SP pass may reserve above what is live at its start, per row
# of the largest prefill pass. Measured: a pipelined pass takes 197 KB a row.
_PASS_BYTES_PER_ROW = 224 * 1024
"""
new = f"""# GPU bytes an eager SP pass may reserve above what is live at its start, per row
# {sys.argv[3]}
_PASS_BYTES_PER_ROW = {int(sys.argv[2])} * 1024
"""
assert len(new.splitlines()[1]) <= 92, new.splitlines()[1]
text = open(path).read()
assert text.count(old) == 1, "expected PL9q9's bound once"
open(path, "w").write(text.replace(old, new))
print("change 3 applied:", new.splitlines()[1:])
