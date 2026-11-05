"""Sequence map of a SASS dump: runs of HMMA/HGMMA/LDL/STL/CALL/RET (where spills sit relative to the MMA loops)."""
import sys, re
lines = open(sys.argv[1]).read().splitlines()
seq = []
for ln in lines:
    m = re.match(r'\s*/\*([0-9a-f]+)\*/\s+(@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)', ln)
    if not m: continue
    op = m.group(3).split('.')[0]
    if op in ('HMMA', 'HGMMA', 'LDL', 'STL', 'CALL', 'RET', 'EXIT'):
        if seq and seq[-1][0] == op: seq[-1][1] += 1
        else: seq.append([op, 1, m.group(1)])
print(' '.join(f'{op}x{c}@{a}' for op, c, a in seq))
