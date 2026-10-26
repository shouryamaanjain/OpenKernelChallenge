import json, math, sys
R='/tmp/claude-1000/-home-ubuntu-okc-work-muse-bf16-proj/ef5f949b-25fd-4acd-af37-1d748425c415/scratchpad/runs/'
d=json.load(open(R+sys.argv[1]))
recs=[r for r in d['result']['records'] if r.get('event')=='benchmark']
loads={}
for r in recs:
    c=r['case']; b=r['baseline_ns']/1000; o=r['median_ns']/1000
    print(f"{c['load']:10s} {c['layer']:9s} m={c['m']:4d} sglang={b:6.2f} ours={o:6.2f} sp={r['speedup']:.3f} raw={r['median_raw_ns']/1000:6.2f} ovh={r['replay_overhead']['overhead_ns']/1000:5.2f} sol={r['speed_of_light_ns']/1000:5.2f}")
    L=loads.setdefault(c['load'],[0,0]); L[0]+=b; L[1]+=o
g=0
for k,(b,o) in loads.items():
    print(f"{k:10s} sglang {b:7.2f} ours {o:7.2f} sp {b/o:.4f}"); g+=math.log(b/o)
print('geo', math.exp(g/len(loads)), 'judge', d['result']['speedup'])
