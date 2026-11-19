#!/usr/bin/env python3
"""b127 predictions: the judge's gate readings over every past job, and the probability of low readings in three
checks, with and without a systematic shrink of the matching prefix by the lookup (prior from the real-weights A/B
runs: first divergence from the fresh1 record, A v B)."""
import glob, json
import numpy as np
R = np.random.default_rng(7)
rows = []
for f in sorted(glob.glob('/home/ubuntu/okc-work/serving/rig/logs/judge-*.json')):
    try: d = json.load(open(f))
    except Exception: continue
    if not isinstance(d, dict) or not d.get('result'): continue
    r = d['result']; co = r.get('correctness') or {}; lt = r.get('later_turns') or {}
    if 'agreement' not in co: continue
    rows.append(dict(job=d['id'][:8], mode=d['mode'], sha=(r.get('patch') or {}).get('sha256', '')[:8],
                     loads=[g['concurrency'] for g in r.get('rungs', [])], mp=co['agreement'], kl=co['decode_kl_mean'],
                     fa=lt.get('first_agreement'), la=lt.get('later_agreement'), le=lt.get('lead_agreement')))
mp = np.array([x['mp'] for x in rows]); kl = np.array([x['kl'] for x in rows])
fa = np.array([x['fa'] for x in rows]); la = np.array([x['la'] for x in rows]); le = np.array([x['le'] for x in rows])
print(f"jobs {len(rows)}: matching prefix mean {mp.mean():.3f} sd {mp.std(ddof=1):.3f} min {mp.min()} max {mp.max()}")
print(f"  decode KL mean {kl.mean():.4f} sd {kl.std(ddof=1):.4f} min {kl.min()} max {kl.max()}; log-sd {np.log(kl).std(ddof=1):.3f}")
print(f"  first agreement values {sorted(set(fa))} counts {[int((fa == v).sum()) for v in sorted(set(fa))]}")
print(f"  later agreement values {sorted(set(la))} counts {[int((la == v).sum()) for v in sorted(set(la))]}")
print(f"  lead agreement values {sorted(set(le))}")
# within-patch spread of the matching prefix (patches with >= 2 jobs)
by = {}
for x in rows: by.setdefault(x['sha'], []).append(x['mp'])
w = [np.var(v, ddof=1) for v in by.values() if len(v) >= 2]
sd_within = np.sqrt(np.mean(w)); sd_between = np.sqrt(max(mp.var(ddof=1) - sd_within ** 2, 0))
print(f"  matching prefix within-patch sd {sd_within:.3f} (from {len(w)} patches), between-patch sd {sd_between:.3f}")
kby = {}
for x in rows: kby.setdefault(x['sha'], []).append(np.log(x['kl']))
wk = [np.var(v, ddof=1) for v in kby.values() if len(v) >= 2]
print(f"  decode KL within-patch log-sd {np.sqrt(np.mean(wk)):.3f}")
# A/B prior on the shrink: first divergence from the fresh1 record, vetoed (A) v active (B), same server
A = [207, 16, 220, 5, 1, 11, 167]; B = [177, 16, 126, 5, 1, 11, 177]
print(f"  A/B first divergence from the record: A {sum(A)} B {sum(B)} ratio {sum(B) / sum(A):.2f} (informative pairs: 207->177, 220->126, 167->177)")
# Monte Carlo of tonight: night effect + per-check noise; shrink factor prior
n = 400_000
night = R.normal(0, sd_between, n); base = 0.153 + night
for name, fac in (("no shrink (1.00)", np.ones(n)), ("shrink x0.85", np.full(n, 0.85)), ("shrink x0.71", np.full(n, 0.71)),
                  ("prior: 1.00 w.p. 0.5, 0.85 w.p. 0.35, 0.71 w.p. 0.15", R.choice([1.0, 0.85, 0.71], n, p=[0.5, 0.35, 0.15]))):
    m = (base[:, None] + R.normal(0, sd_within, (n, 3))) * fac[:, None]
    anyl = (m < 0.065).any(1); meanl = m.mean(1) < 0.09
    print(f"  {name}: per-check matching prefix median {np.median(m):.3f} 80% [{np.percentile(m, 10):.3f}, {np.percentile(m, 90):.3f}]; "
          f"P(any < 0.065) {anyl.mean():.4f}, P(mean of three < 0.09) {meanl.mean():.4f}, P(either) {(anyl | meanl).mean():.4f}")
# decode KL: lognormal fit, three checks, night effect = half the variance
mu, s = np.log(kl).mean(), np.log(kl).std(ddof=1)
for infl in (1.0, 1.15, 1.3):
    k = np.exp(mu + np.log(infl) + R.normal(0, s * 0.7, (n, 1)) + R.normal(0, s * 0.7, (n, 3)))
    print(f"  decode KL x{infl}: per-check median {np.median(k):.4f} 80% [{np.percentile(k, 10):.4f}, {np.percentile(k, 90):.4f}]; P(any of three >= 0.025) {(k >= 0.025).any(1).mean():.4f}")
