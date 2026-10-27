# Fetch the results of the midnight batch (job ids from scratch/midnight2.log): status, speedup, per-load times for
# scored runs, and the log tails (saved to scratch/night/<file>.<job>.log), then print the [tune] tables of each log.
# usage: python3 scratch/fetch_night.py [midnight2.log]
import json, os, re, subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
logf = sys.argv[1] if len(sys.argv) > 1 else root + 'scratch/midnight2.log'
os.makedirs(root + 'scratch/night', exist_ok=True)
cur = None
jobs = []
for line in open(logf):
    m = re.match(r"== (check|submit) (\S+)", line)
    if m:
        cur = m.group(2)
        continue
    m = re.search(r'"(?:id|job_id|job)"\s*:\s*"([0-9a-f]{16})"', line) or re.search(r'\b([0-9a-f]{16})\b', line)
    if m and cur:
        jobs.append((cur, m.group(1)))
        cur = None
if not jobs:   # fallback: today's muse_bf16_proj jobs from okc jobs (newest first), in submission order
    import time
    d = json.loads(subprocess.run(['okc', 'jobs', '--json'], capture_output=True, text=True, timeout=120).stdout)
    rows = d if isinstance(d, list) else d.get('jobs', d.get('rows', []))
    t0 = time.mktime(time.strptime(time.strftime('%Y-%m-%d', time.gmtime()), '%Y-%m-%d')) - time.timezone
    rows = [r for r in rows if r.get('problem') == 'muse_bf16_proj' and r.get('submitted_at', 0) >= t0]
    jobs = [(f"{r.get('mode')}_{i}", r['job_id']) for i, r in enumerate(sorted(rows, key=lambda r: r['submitted_at']))]
    print("job ids from okc jobs:", jobs)
for f, job in jobs:
    try:
        d = json.loads(subprocess.run(['okc', 'status', job, '--json'], capture_output=True, text=True, timeout=120).stdout)
    except Exception as e:
        print(f"{f} {job}: status failed {e}")
        continue
    r = d.get('result') or {}
    base = os.path.basename(f).replace('.py', '')
    out = root + f'scratch/night/{base}.{job}.log'
    open(out, 'w').write(r.get('log_tail') or '')
    print(f"{f} {job}: {d.get('status')} passed={r.get('passed')} speedup={r.get('speedup')} err={str(r.get('error'))[:120]}")
    recs = [x for x in (r.get('records') or []) if x.get('event') == 'benchmark']
    if recs:
        loads = {}
        for b in recs:
            c = b['case']
            ours = b['baseline_ns'] / b['speedup'] / 1000
            loads.setdefault(c['load'], [0, 0])
            loads[c['load']][0] += ours; loads[c['load']][1] += b['baseline_ns'] / 1000
            print(f"   {c['load']:10s} m={c['m']:4d} {c['layer']:9s} {ours:6.2f} us  x{b['speedup']:.3f}")
        for k, (o, s_) in loads.items():
            print(f"   load {k}: {o:.2f} us x{s_ / o:.3f}")
print("logs in scratch/night/; tables: python3 scratch/tune_table.py scratch/night/*.log")
