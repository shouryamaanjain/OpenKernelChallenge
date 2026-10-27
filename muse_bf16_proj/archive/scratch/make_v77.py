# v77 = v74 + og (o projection at m=128/256: swap-AB SS-wgmma over the whole K, src/og.cu from scratch/agent_o).
# Candidate ("og", NT, NWG, KQ, STG, WP); WP=1 uses W pre-swizzled into k-block tiles by pack_w in prepare().
# usage: python3 scratch/make_v77.py <out_tmpl> <cands_file>; then python3 src/mk2.py <out_tmpl> sub_v77.py
import subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out, cands = sys.argv[1], sys.argv[2]
subprocess.run(['python3', root + 'scratch/make_v74.py', out, cands], check=True, cwd=root)
s = open(root + out).read()
def rep(old, new):
    global s
    assert s.count(old) == 1, old[:90]
    s = s.replace(old, new)
rep('@@RX_CU@@\n', '@@RX_CU@@\n@@OG_CU@@\n')
rep('void rx_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t WR);\n',
    'void rx_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t WR);\n'
    'void og_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t NWG, int64_t KQ, int64_t STG, int64_t WP, torch::Tensor dbg, int64_t abl, int64_t MW, int64_t CL);\n')
rep('"rtc2_run", "rx_run"]', '"rtc2_run", "rx_run", "og_run"]')
OG_PY = '''

def pack_w_og(w):
    """og (WP=1): [N, K] bf16 -> [N / 64][K / 64][64 rows][64 k] k-block tiles in the 128B-swizzle layout (16 B chunk c of
    row r stored at chunk c ^ (r % 8)), one 8 KB bulk copy per stage. A lossless permutation of the weights."""
    N, K = w.shape
    KB = K // 64
    t = w.contiguous().view(N // 64, 64, KB, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(64, device=w.device)
    srcc = torch.arange(8, device=w.device)[None, :] ^ (r[:, None] % 8)
    return torch.gather(t, 3, srcc.view(1, 1, 64, 8, 1).expand(N // 64, KB, 64, 8, 8)).contiguous()

'''
rep('\ndef plan_rd(S, KB, WK, CS, rows, cols, hb, lb, WR=1):', OG_PY + '\ndef plan_rd(S, KB, WK, CS, rows, cols, hb, lb, WR=1):')
rep('''    if ch[0] == "ol":
        ext.ol_run(st[layer], x, out, ch[1])
        return''', '''    if ch[0] == "ol":
        ext.ol_run(st[layer], x, out, ch[1])
        return
    if ch[0] == "og":   # ("og", NT, NWG, KQ, STG, WP): m <= NT
        ext.og_run(st[layer + "_ogpk"] if ch[5] else st[layer], x, out, ch[1], ch[2], ch[3], ch[4], ch[5], st["nodbg"], 0, 1, 1)
        return''')
rep('''                  if ch[0] == "lt":
                      if "lt_cfg" not in st:''', '''                  if ch[0] == "og":
                      if ch[5] and name + "_ogpk" not in st:
                          st[name + "_ogpk"] = pack_w_og(w)
                      continue
                  if ch[0] == "lt":
                      if "lt_cfg" not in st:''')
s = s.replace('Dense projections with losslessly compressed weights (v74)', 'Dense projections with losslessly compressed weights (v77)')
open(root + out, 'w').write(s)
print("v77: og candidates")
