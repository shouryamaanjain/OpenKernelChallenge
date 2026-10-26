# fetch every job listed in scratch/night/oct27_jobs.txt (okc status --json) into scratch/night/<label>.json and print
# its state; finished jobs are summarized with summarize.py into scratch/night/<label>.txt
import json, re, subprocess, sys, os
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
jobs_file = sys.argv[1] if len(sys.argv) > 1 else root + 'scratch/night/oct27_jobs.txt'
for line in open(jobs_file):
    m = re.match(r'^(\S+) (.*)$', line.strip())
    if not m or not m.group(1).startswith(('scored_', 'check_')):
        continue
    label, rest = m.group(1), m.group(2)
    jm = re.search(r'"(?:job|id)"\s*:\s*"([0-9a-f]{8,})"', rest) or re.search(r'\b([0-9a-f]{16})\b', rest)
    if not jm:
        print(label, 'no job id in:', rest[:200]); continue
    job = jm.group(1)
    r = subprocess.run(['okc', 'status', job, '--json'], capture_output=True, text=True, cwd=root)
    path = root + f'scratch/night/{label}.json'
    open(path, 'w').write(r.stdout)
    try:
        d = json.loads(r.stdout)
    except Exception:
        print(label, job, 'unparsable status'); continue
    st = d.get('status') or (d.get('result') or {}).get('status')
    print(label, job, 'status', st)
    if st in ('done', 'passed', 'failed', 'error', 'ok') or (d.get('result') or {}).get('summary'):
        s = subprocess.run(['python3', root + 'scratch/night/summarize.py', path], capture_output=True, text=True)
        open(root + f'scratch/night/{label}.txt', 'w').write(s.stdout + s.stderr)
