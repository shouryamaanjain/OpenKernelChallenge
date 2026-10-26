# tuner lines from okc status JSONs -> per shape: candidates sorted by first-pass time, second-pass times, pick
# usage: tunetab.py <status.json> [<status.json> ...]
import json, sys, re, ast
for path in sys.argv[1:]:
    d = json.load(open(path))
    res = d.get('result') or d
    log = res.get('log_tail') or ''
    print("==", path)
    for line in log.split('\n'):
        m = re.match(r'^\[tune\] (\S+) m=(\d+): (.*?)( \| 2nd: ([0-9. ]+))? -> (.*)$', line)
        if not m: continue
        layer, mm, body, _, second, pick = m.groups()
        items = []
        for part in body.split(' | '):
            k = part.rfind(' ')
            try: items.append((part[:k], float(part[k + 1:])))
            except ValueError: pass
        items.sort(key=lambda t: t[1])
        sec = (second or '').split()
        print(f"{layer:9s} m={mm:>3s} pick {pick}  2nd {' '.join(sec)}")
        for c, t in items[:6]: print(f"      {t:6.1f}  {c}")
