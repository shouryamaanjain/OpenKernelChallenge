import glob, os, collections
from safetensors import safe_open
SP={200001:"<eot_text>",200007:"<eom>",200008:"<eot>",200022:"<start>",200023:"<msg>",140680:"assistant",21188:"tool"}
for run in sorted(glob.glob("/nvme/records/*")):
    files=sorted(glob.glob(run+"/*/*/record.safetensors"))
    cnt=collections.Counter(); role=collections.Counter(); n=0
    for f in files:
        try:
            with safe_open(f,"np") as s: out=s.get_tensor("output_ids").tolist()
        except Exception:
            continue
        n+=1; k=0
        for i,x in enumerate(out[:-2]):
            if x==200008:
                k+=1
                nxt=out[i+1]
                cnt[(min(k,3), SP.get(nxt, "other"))]+=1
                if nxt==200022: role[(min(k,3), SP.get(out[i+2],"other"))]+=1
    print(os.path.basename(run), "turns", n, "| after k-th eot ->", dict(sorted(cnt.items())), "| role after eot+start:", dict(sorted(role.items())))
