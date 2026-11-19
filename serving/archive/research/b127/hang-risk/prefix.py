import json, struct, sys, numpy as np
R = "/opt/dlami/nvme/okc/records/fresh1"
DT = {"I64": np.int64, "I32": np.int32, "U32": np.uint32, "I16": np.int16}
def load(conv, turn, key):
    p = f"{R}/{conv}/{turn}/record.safetensors"
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
        m = h[key]; a, b = m["data_offsets"]
        f.seek(8 + n + a)
        return np.frombuffer(f.read(b - a), dtype=DT[m["dtype"]]).tolist()
def lcp(x, y):
    i = 0
    for a, b in zip(x, y):
        if a != b: break
        i += 1
    return i
turns = [t.split("/") for t in sys.argv[1].split(",")]
P = {}
for c, t in turns:
    P[c+"/"+t] = load(c, t, "prompt_ids")
    o = load(c, t, "output_ids")
    print(c+"/"+t, "prompt", len(P[c+"/"+t]), "output", len(o))
keys = list(P)
for i in range(len(keys)):
    for j in range(i):
        print(keys[j], "vs", keys[i], "common prefix", lcp(P[keys[j]], P[keys[i]]))
