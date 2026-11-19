import json, struct, sys, numpy as np
sys.path.insert(0, '/work/serving/research/b118')
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/nvme/muse", trust_remote_code=True)
def load(path):
    with open(path,'rb') as f:
        n=struct.unpack('<Q',f.read(8))[0]; hdr=json.loads(f.read(n)); out={}
        for k in ('prompt_ids','output_ids'):
            s,t=hdr[k]['data_offsets']; f.seek(8+n+s); out[k]=np.frombuffer(f.read(t-s),dtype=np.int32).astype(np.int64)
    return out
def best_match(seq, end, cap=16):
    best_m, best_i = 0, -1
    cand = np.nonzero(seq[:end] == seq[end])[0]
    for i in cand[::-1]:
        m = 1
        while m < cap and i - m >= 0 and seq[i - m] == seq[end - m]: m += 1
        if m > best_m: best_m, best_i = m, i
        if best_m == cap: break
    return best_m, best_i
for line in open('/work/serving/research/b117/ab-cand/on.jsonl'):
    d=json.loads(line); conv,turn=d['turn'].split('/')
    r=load(f'/nvme/records/fresh1/{conv}/{turn}/record.safetensors'); rec=r['output_ids']; run=np.array(d['output_ids'])
    P=len(r['prompt_ids']); k=d['first_diff_vs_fresh1']
    if k is None: print(d['turn'], 'identical'); continue
    print('='*90); print(d['turn'], 'first diff', k, 'steps', d['spec_verify_ct'])
    print(' REC:', repr(tok.decode(rec[max(0,k-14):k+10].tolist())))
    print(' RUN:', repr(tok.decode(run[max(0,k-14):k+10].tolist())))
    # chain at anchors k-1, k-2, ... (the anchor whose step produced token k is at most 7 back)
    seq=np.concatenate([r['prompt_ids'], run[:k]])            # true common prefix up to index k-1
    for back in range(1,8):
        a=P+k-back                                             # anchor = reply index k-back
        if a < P-1: break
        m,i=best_match(seq[:a+1], a)
        if m>=3:
            q=a-i; chain=[int(seq[i+1+(j%q)]) for j in range(7)]
            lead_run=0
            full=np.concatenate([r['prompt_ids'], run])
            while lead_run<7 and a+1+lead_run < len(full) and chain[lead_run]==full[a+1+lead_run]: lead_run+=1
            fullr=np.concatenate([r['prompt_ids'], rec]); lead_rec=0
            while lead_rec<7 and chain[lead_rec]==fullr[a+1+lead_rec]: lead_rec+=1
            print(f'   anchor reply idx {k-back}: match {m}, chain {chain}, chain lead vs RUN {lead_run}, vs REC {lead_rec}  | chain text {tok.decode(chain)!r}')
