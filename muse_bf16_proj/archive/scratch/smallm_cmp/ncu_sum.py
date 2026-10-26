# Summarize ncu_time.sh CSVs: python3 ncu_sum.py tag
import csv, glob, statistics, sys, io
tag = sys.argv[1]
rows = []
for f in sorted(glob.glob(f'ncu/t_{tag}_*.csv')):
    txt = open(f).read()
    i = txt.find('"ID"')
    if i < 0:
        print(f, 'no data:', txt[-300:].replace('\n', ' | ')); continue
    v = []
    for x in csv.DictReader(io.StringIO(txt[i:])):
        try:
            v.append(float(x.get('gpu__time_duration.sum', '').replace(',', '')))
        except ValueError:
            pass
    if v:
        rows.append((statistics.median(v), f, min(v), max(v), len(v)))
for med, f, lo, hi, n in sorted(rows):
    print(f"{f.split('t_' + tag + '_')[1][:-4]:36s} median {med:6.0f} ns  [{lo:.0f}-{hi:.0f}] n={n}")
