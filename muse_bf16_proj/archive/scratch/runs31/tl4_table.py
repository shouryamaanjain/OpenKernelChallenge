# Compact table of the [tl4] per-phase timelines in an H200 run log next to the judge time and the stream floor
# (1.9 + MB / 4.64 judge us): where does each small-m rd pick lose time (first unit / loop / smem reduce / end / spread)?
#   python3 scratch/runs31/tl4_table.py scratch/runs31/probe_v143mxstl_chk.txt
import re, sys
txt = open(sys.argv[1], errors='ignore').read()
MB = {('qkv_gate', None): 28.31, ('pooler', None): 50.33, ('o', None): 12.58, ('router', None): 6.82}
def mb(layer, m):
    if layer == 'unpooler': return 6.29 if m <= 8 else 50.33
    return MB[(layer, None)]
judge = {}
for line in txt.splitlines():
    g = re.match(r"SHAPE \w+\s+\d+\s+(\w+)\s+m=(\d+)\s+ours\s+([0-9.]+)", line)
    if g: judge[(g.group(1), int(g.group(2)))] = float(g.group(3))
print(f"{'shape':16s} {'which':7s} {'ctas':>4s} {'first':>15s} {'loop':>15s} {'smem':>15s} {'end':>15s} {'gt end':>11s} | judge  floor  excess")
for line in txt.splitlines():
    g = re.match(r"\[tl4\] (\w+) m=(\d+) (pick|MX alt|MX base|BQ alt)[^:]*?(\(.*?\)) ctas (\d+): .*?gt end med ([0-9.]+) max ([0-9.]+).*?"
                 r"first ([0-9./]+) \| loop ([0-9./]+) \| smem ([0-9./]+) \| end ([0-9./]+)", line)
    if not g: continue
    layer, m = g.group(1), int(g.group(2))
    j = judge.get((layer, m)); fl = 1.9 + mb(layer, m) / 4.64
    tail = f"{j:6.2f} {fl:6.2f} {j - fl:+6.2f}" if j is not None and g.group(3) == 'pick' else ''
    print(f"{layer + ' m=' + str(m):16s} {g.group(3)[:7]:7s} {g.group(5):>4s} {g.group(8):>15s} {g.group(9):>15s} {g.group(10):>15s} "
          f"{g.group(11):>15s} {g.group(6) + '/' + g.group(7):>11s} | {tail}")
