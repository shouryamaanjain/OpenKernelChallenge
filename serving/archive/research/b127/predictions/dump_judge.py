import json, glob, os, datetime
rows=[]
for f in sorted(glob.glob('/home/ubuntu/okc-work/serving/rig/logs/judge-*.json')):
    try: d=json.load(open(f))
    except Exception as e: print(f, 'ERR'); continue
    if not isinstance(d,dict): continue
    r=d.get('result') or {}
    t=d.get('created_at')
    ts=datetime.datetime.utcfromtimestamp(t).strftime('%m-%d %H:%M') if t else '?'
    co=r.get('correctness') or {}; lt=r.get('later_turns') or {}
    fr=(r.get('frontier') or {}).get('score')
    sh=(r.get('patch') or {}).get('sha256','')[:8]
    for g in r.get('rungs') or []:
        rows.append((ts, d.get('id','')[:8], d.get('mode'), sh, g.get('concurrency'), g.get('acceptance'), g.get('tok_s_per_user_p50'), g.get('tok_s_per_gpu'), g.get('tok_s_per_user_e2e'), g.get('ttft_first_p90_s'), g.get('spread'), co.get('agreement'), co.get('decode_kl_mean'), lt.get('first_agreement'), lt.get('later_agreement'), lt.get('lead_agreement'), fr, r.get('passed')))
for x in rows: print(' '.join(str(v) for v in x))
