import json, struct, numpy as np
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/nvme/muse", trust_remote_code=True)
def load(path):
    with open(path,'rb') as f:
        n=struct.unpack('<Q',f.read(8))[0]; hdr=json.loads(f.read(n)); out={}
        for k in ('prompt_ids','output_ids'):
            s,t=hdr[k]['data_offsets']; f.seek(8+n+s); out[k]=np.frombuffer(f.read(t-s),dtype=np.int32)
    return out
rec=load('/nvme/records/fresh1/t00222/009/record.safetensors')['output_ids'].tolist()
run=json.loads(open('/work/serving/research/b117/ab-cand/on.jsonl').readline())['output_ids']
print("REC[30:80]:", repr(tok.decode(rec[30:80])))
print("RUN[30:84]:", repr(tok.decode(run[30:84])))
print("rec tok 58:", rec[58], repr(tok.decode([rec[58]])), "| run tok 58:", run[58], repr(tok.decode([run[58]])))
