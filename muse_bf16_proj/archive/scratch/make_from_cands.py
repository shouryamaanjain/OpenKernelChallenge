# Build a submission from the v72 template with a given candidate dict; the wq / rx / rd instantiation lists are derived
# from the candidates (so sweep winners outside the default lists still compile).
# usage: python3 scratch/make_from_cands.py <version, e.g. v73> <cands_file> -> sub_<version>.py
import ast, subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
ver, cfile = sys.argv[1], sys.argv[2]
src = open(root + cfile).read()
cands = ast.literal_eval(src[src.index('{'):src.rindex('}') + 1])
KB = {"qkv_gate": 128, "pooler": 128, "o": 16, "unpooler": 64}
wq, rx, rd, wqx = [], [], [], []
for (layer, m), cl in cands.items():
    for ch in cl:
        if ch[0] == "wqx":
            t = f"X({ch[1]}, {ch[2]}, {ch[3]}, {ch[4]})"
            if t not in wqx: wqx.append(t)
        elif ch[0] == "wq":
            t = f"X({ch[1]}, {ch[2]}, {ch[3]}, {ch[4]}, {ch[5]}, {ch[6] + 1280 * (ch[12] if len(ch) > 12 else 0) + 5120 * (len(ch) > 11 and ch[11] == 2) + 10240 * (ch[13] if len(ch) > 13 else 0) + 20480 * (ch[14] if len(ch) > 14 else 0) + 40960 * (ch[15] if len(ch) > 15 else 0)}, {ch[7]})"   # + chunked W (GS)
            if t not in wq: wq.append(t)
        elif ch[0] == "rx":
            t = f"X({ch[1]}, {ch[2]}, {ch[3]}, {ch[4]}, {ch[5]}, {KB[layer] // (ch[4] * ch[3])})"
            if t not in rx: rx.append(t)
        elif ch[0] == "rd":
            kuc = KB[layer] // (ch[4] * ch[3]) if (ch[5] >> 5) & 1 else 0
            t = f"RDX({ch[1]}, {ch[2]}, {ch[3]}, {ch[4]}, {kuc}, {ch[5]})"
            if t not in rd: rd.append(t)
tmpl = f'src/sub{ver[1:]}_tmpl.py'
import os
GEN = os.environ.get("GEN", "make_v72.py")   # template generator (make_v74.py: + 11-bit rd candidates)
subprocess.run(['python3', root + 'scratch/' + GEN, tmpl, 'scratch/v72_cands.txt'], check=True, cwd=root)
s = open(root + tmpl).read()
i = s.index('CANDS = {')
j = s.index('\n}\n', i) + 3
s = s[:i] + 'CANDS = {\n' + ''.join(f'    {k!r}: {v!r},\n' for k, v in cands.items()) + '}\n' + s[j:]
defs = ('#define WQ_LIST(X) ' + ' '.join(wq) + '\n') if wq else ''
defs += ('#define RX_LIST(X) ' + ' '.join(rx) + '\n') if rx else ''
defs += ('#define RD_XLIST ' + ' '.join(rd) + '\n') if rd else ''
defs += ('#define WQX_LIST(X) ' + ' '.join(wqx) + '\n') if wqx else ''
k = s.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""')
s = s[:k] + '\n' + defs + s[k:]
s = s.replace('Dense projections with losslessly compressed weights (v72)', f'Dense projections with losslessly compressed weights ({ver})')
s = s.replace('Dense projections with losslessly compressed weights (v74)', f'Dense projections with losslessly compressed weights ({ver})')
s = s.replace('Dense projections with losslessly compressed weights (v77)', f'Dense projections with losslessly compressed weights ({ver})')
s = s.replace('Dense projections with losslessly compressed weights (v78)', f'Dense projections with losslessly compressed weights ({ver})')
s = s.replace('Dense projections with losslessly compressed weights (v79)', f'Dense projections with losslessly compressed weights ({ver})')
open(root + tmpl, 'w').write(s)
subprocess.run(['python3', root + 'src/mk2.py', tmpl, f'sub_{ver}.py'], check=True, cwd=root)
print(f"sub_{ver}.py: {sum(len(v) for v in cands.values())} candidates; wq {len(wq)}, rx {len(rx)}, rd extra {len(rd)}")
