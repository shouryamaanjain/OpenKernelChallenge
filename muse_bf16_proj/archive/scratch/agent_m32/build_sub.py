# Build a candidate submission with xq candidates into scratch/agent_m32/ (scratch/make_from_cands.py, but every output
# stays in this directory and the GEN layer is scratch/agent_m32/make_xq.py over the v98 chain).
# usage: python3 scratch/agent_m32/build_sub.py <name, e.g. m32a> <cands file> -> scratch/agent_m32/sub_<name>.py
import ast, os, subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
name, cfile = sys.argv[1], sys.argv[2]
src = open(root + cfile if not cfile.startswith('/') else cfile).read()
cands = ast.literal_eval(src[src.index('{'):src.rindex('}') + 1])
KB = {"qkv_gate": 128, "pooler": 128, "o": 16, "unpooler": 64}
wq, rx, rd, xq = [], [], [], []
for (layer, m), cl in cands.items():
    for ch in cl:
        if ch[0] == "xq":
            t = "X(%s, 0)" % ", ".join(map(str, ch[1:10]))
            if t not in xq: xq.append(t)
        elif ch[0] == "wq":
            t = f"X({ch[1]}, {ch[2]}, {ch[3]}, {ch[4]}, {ch[5]}, {ch[6] + 1280 * (ch[12] if len(ch) > 12 else 0) + 5120 * (len(ch) > 11 and ch[11] == 2)}, {ch[7]})"
            if t not in wq: wq.append(t)
        elif ch[0] == "rx":
            t = f"X({ch[1]}, {ch[2]}, {ch[3]}, {ch[4]}, {ch[5]}, {KB[layer] // (ch[4] * ch[3])})"
            if t not in rx: rx.append(t)
        elif ch[0] == "rd":
            kuc = KB[layer] // (ch[4] * ch[3]) if (ch[5] >> 5) & 1 else 0
            t = f"RDX({ch[1]}, {ch[2]}, {ch[3]}, {ch[4]}, {kuc}, {ch[5]})"
            if t not in rd: rd.append(t)
tmpl = f'scratch/agent_m32/sub{name}_tmpl.py'
subprocess.run(['python3', root + 'scratch/agent_m32/make_xq.py', tmpl, 'scratch/v72_cands.txt'], check=True, cwd=root)
s = open(root + tmpl).read()
i = s.index('CANDS = {')
j = s.index('\n}\n', i) + 3
s = s[:i] + 'CANDS = {\n' + ''.join(f'    {k!r}: {v!r},\n' for k, v in cands.items()) + '}\n' + s[j:]
defs = ('#define WQ_LIST(X) ' + ' '.join(wq) + '\n') if wq else ''
defs += ('#define RX_LIST(X) ' + ' '.join(rx) + '\n') if rx else ''
defs += ('#define RD_XLIST ' + ' '.join(rd) + '\n') if rd else ''
defs += ('#define XQ_LIST(X) ' + ' '.join(xq) + '\n') if xq else ''
k = s.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""')
s = s[:k] + '\n' + defs + s[k:]
for v in ('v72', 'v74', 'v77', 'v78', 'v79'):
    s = s.replace(f'Dense projections with losslessly compressed weights ({v})', f'Dense projections with losslessly compressed weights ({name})')
open(root + tmpl, 'w').write(s)
subprocess.run(['python3', root + 'src/mk2.py', tmpl, f'scratch/agent_m32/sub_{name}.py'], check=True, cwd=root)
print(f"scratch/agent_m32/sub_{name}.py: {sum(len(v) for v in cands.values())} candidates; xq {len(xq)}, wq {len(wq)}, rx {len(rx)}, rd extra {len(rd)}")
