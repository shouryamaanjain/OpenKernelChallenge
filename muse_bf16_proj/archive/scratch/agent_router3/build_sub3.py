# agent_router3: build a submission from make_rtx.py (on make_v90.py) + a cands file, all outputs in scratch/agent_router3/
# (same steps as scratch/make_from_cands.py: CANDS replaced, wq / rx / rd instantiation lists derived from the cands).
# usage: python3 scratch/agent_router3/build_sub3.py <name> <cands_file>
#        -> scratch/agent_router3/<name>_tmpl.py, scratch/agent_router3/<name>.py
import ast, subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
d = 'scratch/agent_router3/'
name, cfile = sys.argv[1], sys.argv[2]
src = open(root + cfile if not cfile.startswith('/') else cfile).read()
cands = ast.literal_eval(src[src.index('{'):src.rindex('}') + 1])
KB = {"qkv_gate": 128, "pooler": 128, "o": 16, "unpooler": 64}
wq, rx, rd = [], [], []
for (layer, m), cl in cands.items():
    for ch in cl:
        if ch[0] == "wq":
            t = f"X({ch[1]}, {ch[2]}, {ch[3]}, {ch[4]}, {ch[5]}, {ch[6]}, {ch[7]})"
            if t not in wq: wq.append(t)
        elif ch[0] == "rx":
            t = f"X({ch[1]}, {ch[2]}, {ch[3]}, {ch[4]}, {ch[5]}, {KB[layer] // (ch[4] * ch[3])})"
            if t not in rx: rx.append(t)
        elif ch[0] == "rd":
            kuc = KB[layer] // (ch[4] * ch[3]) if (ch[5] >> 5) & 1 else 0
            t = f"RDX({ch[1]}, {ch[2]}, {ch[3]}, {ch[4]}, {kuc}, {ch[5]})"
            if t not in rd: rd.append(t)
tmpl = d + name + '_tmpl.py'
subprocess.run(['python3', root + d + 'make_rtx.py', tmpl, 'scratch/v72_cands.txt'], check=True, cwd=root)
s = open(root + tmpl).read()
i = s.index('CANDS = {')
j = s.index('\n}\n', i) + 3
s = s[:i] + 'CANDS = {\n' + ''.join(f'    {k!r}: {v!r},\n' for k, v in cands.items()) + '}\n' + s[j:]
defs = ('#define WQ_LIST(X) ' + ' '.join(wq) + '\n') if wq else ''
defs += ('#define RX_LIST(X) ' + ' '.join(rx) + '\n') if rx else ''
defs += ('#define RD_XLIST ' + ' '.join(rd) + '\n') if rd else ''
k = s.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""')
s = s[:k] + '\n' + defs + s[k:]
open(root + tmpl, 'w').write(s)
subprocess.run(['python3', root + 'src/mk2.py', tmpl, d + name + '.py'], check=True, cwd=root)
print(f"{d}{name}.py: {sum(len(v) for v in cands.values())} candidates")
