# Decode SM90 SASS control bits from `cuobjdump -sass` output: stall, yield, write/read scoreboard, wait mask.
# usage: cuobjdump -sass x.so | python sassctl.py <function-substring> [grep-regex]
import sys, re
fn = sys.argv[1]
pat = re.compile(sys.argv[2]) if len(sys.argv) > 2 else None
lines = sys.stdin.read().split('\n')
on = False
prev = None
for ln in lines:
    if 'Function :' in ln:
        on = fn in ln
        continue
    if not on:
        continue
    m = re.match(r'\s*/\*([0-9a-f]{4})\*/\s*(.*?)\s*;?\s*/\* (0x[0-9a-f]+) \*/', ln)
    if m:
        prev = (m.group(1), m.group(2))
        continue
    m2 = re.match(r'\s*/\* (0x[0-9a-f]+) \*/', ln)
    if m2 and prev:
        hi = int(m2.group(1), 16)
        stall = (hi >> 41) & 0xF; yld = (hi >> 45) & 1; wb = (hi >> 46) & 7; rb = (hi >> 49) & 7; wm = (hi >> 52) & 0x3F
        addr, ins = prev
        prev = None
        if pat is None or pat.search(ins):
            wbs = '-' if wb == 7 else str(wb)
            rbs = '-' if rb == 7 else str(rb)
            wms = ''.join(str(i) for i in range(6) if wm >> i & 1) or '-'
            print(f'{addr}  S{stall:02d} Y{yld} W{wbs} R{rbs} wait[{wms:6s}]  {ins}')
