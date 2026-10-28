# agent_fl integration: <base generator> (default agent_router3/make_rtx.py = the v91 chain) + src/fl.cu (small-m lockstep
# TMA-ring GEMV kernels) as tuner candidates for qkv_gate / pooler / o at m <= 8:
#   ("fl", NW, SPC, UPS, R, XM, ESR, SO, OB, PC, KL)   NW consumer warps + 1 producer warp per CTA, SPC 16-row strips
#        per CTA, stage = UPS chunks of NW units (one bulk copy; PC 1: one copy per chunk), R-stage ring, XM x mode (even:
#        L1 loads 1 + XM / 2 chunks ahead; odd: x in shared memory, 1 / 3 / 5 = stream at once / after x / after stage
#        0), ESR escape-record slots per warp, SO stage-major stream, OB launch-bounds min blocks per SM, KL k layout
#        (0 interleaved, 1 blocked). PC / KL may be omitted (0).
# FL_LIST (the kernel instantiations) comes from the fl tuples of the candidates file (env FL_CANDS, default
# scratch/agent_fl/fl_cands.txt): make_from_cands.py hands its GEN only scratch/v72_cands.txt.
# usage: GEN=agent_fl/make_fl.py python3 scratch/make_from_cands.py vNN scratch/agent_fl/fl_cands.txt
#        env FL_BASE: the generator this one extends (default agent_router3/make_rtx.py)
import ast, os, subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out, cands = sys.argv[1], sys.argv[2]
base = os.environ.get('FL_BASE', 'agent_router3/make_rtx.py')
subprocess.run(['python3', root + 'scratch/' + base, out, cands], check=True, cwd=root)
s = open(root + out).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, (old[:90], s.count(old))
    s = s.replace(old, new)


cf = os.environ.get('FL_CANDS', 'scratch/agent_fl/fl_cands.txt')
src = open(root + cf).read()
C = ast.literal_eval(src[src.index('{'):src.rindex('}') + 1])
KBL = {"qkv_gate": 128, "pooler": 128, "o": 16, "unpooler": 64}
fl = []
for (layer, m), cl in C.items():
    for ch in cl:
        if ch[0] == "fl":
            NW, SPC, UPS, R, XM, ESR, SO, OB = ch[1:9]
            PC, KL = (ch[9] if len(ch) > 9 else 0), (ch[10] if len(ch) > 10 else 0)
            assert m <= 8 and layer in ("qkv_gate", "pooler", "o"), ("fl: m <= 8, qkv_gate / pooler / o", layer, m)
            t = f"X({NW}, {SPC}, {KBL[layer] * SPC // NW}, {UPS}, {R}, {XM}, {ESR}, {SO}, {OB}, {PC}, {KL})"
            if t not in fl:
                fl.append(t)
rep('@@RTX_CU@@\n', '@@RTX_CU@@\n#define FL_LIST(X) ' + ' '.join(fl) + '\n@@FL_CU@@\n')
rep('void rtx_run(torch::Tensor wp,', 'void fl_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t base, int64_t cfg);\n'
    'void rtx_run(torch::Tensor wp,')
rep('"rq_zc_run", "rq_zs_run", "rtx_run"]', '"rq_zc_run", "rq_zs_run", "rtx_run", "fl_run"]')
# host side: chunk-order streams + VE records (scratch/agent_fl/flpack.py)
flpy = open(root + 'scratch/agent_fl/flpack.py').read().split('import torch', 1)[1]
rep('\ndef plan_rd(', '\n# fl host side (src/fl.cu)' + flpy + '\n\ndef plan_rd(')
rep('''    if ch[0] == "cublas":
        torch.mm(x, st[layer][:n].t(), out=out)
        return''', '''    if ch[0] == "cublas":
        torch.mm(x, st[layer][:n].t(), out=out)
        return
    if ch[0] == "fl":     # ("fl", NW, SPC, UPS, R, XM, ESR, SO, OB[, PC, KL]): lockstep TMA-ring GEMV, m <= 8 (src/fl.cu)
        ext.fl_run(st[f"{layer}_fl_{ch[1]}_{ch[2]}_{ch[3]}_{ch[6]}_{ch[7]}_{ch[10] if len(ch) > 10 else 0}"], x, out, st[layer + "_base"],
                   fl_cfg(*ch[1:]))
        return''')
rep('''                  key = (name + ("_s" if sliced else ""), ch)
                  if ch[0] == "og":''', '''                  key = (name + ("_s" if sliced else ""), ch)
                  if ch[0] == "fl":   # chunk-order stream with inline VE records (shared by every R / XM / OB)
                      assert not sliced and b <= 8, "fl: m <= 8, unsliced layers"
                      kl_ = ch[10] if len(ch) > 10 else 0
                      fk_ = f"{name}_fl_{ch[1]}_{ch[2]}_{ch[3]}_{ch[6]}_{ch[7]}_{kl_}"
                      if fk_ not in st:   # AssertionError (a warp with more than ESR escapes): the tuner skips the candidate
                          st[fk_] = fl_stream(comp, ch[1], ch[2], ch[3], ch[6], ch[7], kl_).to(dev)
                      continue
                  if ch[0] == "og":''')
open(root + out, 'w').write(s)
print(f"fl: {len(fl)} fl instantiations")
