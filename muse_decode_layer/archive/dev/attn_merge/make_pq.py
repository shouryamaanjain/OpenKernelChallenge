"""attention session file -> PQ build (PQ default 1 + Q.K^T high plane from registers under PQ, low plane from smem):
python make_pq.py in.py out.py"""
import re, sys
s = open(sys.argv[1]).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:120])
    s = s.replace(old, new)


rep("#define PQ 0   // 1: q_len-8 FP8 kernels", "#define PQ 1   // 1: q_len-8 FP8 kernels")
rep("""      if (QRS && !PQ) {
        wgmma_rs_n64h(sh, qf[0], dk, 0);
        wgmma_rs_n64h(sh, qf[1], dk + 2, 1);
      } else {""", """      if (QRS) {   // high query plane from registers; PQ: low plane (+ 2 * 64 * 64 bytes = 512 descriptor units) from shared memory
        wgmma_rs_n64h(sh, qf[0], dk, 0);
        wgmma_rs_n64h(sh, qf[1], dk + 2, 1);
        if (PQ) {
          wgmma_ss_n64h(sh, dq + 512, dk, 1);
          wgmma_ss_n64h(sh, dq + 514, dk + 2, 1);
        }
      } else {""")
s = re.sub(r'load_inline\("muse_attn_(v\w+?)"', lambda m: f'load_inline("muse_attn_{m.group(1)}pq"', s)
open(sys.argv[2], "w").write(s)
print("wrote", sys.argv[2], len(s))
