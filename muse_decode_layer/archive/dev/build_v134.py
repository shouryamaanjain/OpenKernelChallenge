"""v134 = v133 with the split's q,k,v rows on the proj session's GEMV kernels (a second compressed instance "pja":
1280 rows, tuned in prepare like the full qkv) instead of wgemmc (H100 d1 timeline: wgemmc 1280 rows 10.4 us vs sk16
all 2304 rows 11.9), bf16 into the attention; the gate GEMV's grid leaves one SM per attention CTA (its CTAs must all
start while the attention runs: in v133 the late ones ended the gate kernel 8 us after the attention)."""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v133.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v134.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v134"
src = open(SRC).read()
OLDTAG = re.search(r'"muse_layer_(v\d+)_moe"', src).group(1)


def rep(s, old, new, cnt=1):
    assert s.count(old) == cnt, (s.count(old), old[:140])
    return s.replace(old, new)


# ---- _pj_* with a key prefix
i0 = src.index("def _pj_prepare(st, w):")
i1 = src.index("def _sib_e5m3(")
pj = src[i0:i1]
pj = pj.replace("def _pj_prepare(st, w):", "def _pj_prepare(st, w, pfx=\"pj\"):")
pj = pj.replace("def _pj_run(st, ch, x, out):", "def _pj_run(st, ch, x, out, pfx=\"pj\"):")
pj = pj.replace("def _pj_tune(st, w):", "def _pj_tune(st, w, pfx=\"pj\"):")
pj = pj.replace("def _pj_qkv(st, x, out):", "def _pj_qkv(st, x, out, pfx=\"pj\"):")
pj = re.sub(r'st\["pj_([A-Za-z0-9_]+)"\]', r'st[pfx + "_\1"]', pj)
pj = pj.replace("_pj_run(st, ch, xin, out)", "_pj_run(st, ch, xin, out, pfx)")
pj = pj.replace('_pj_run(st, st[pfx + "_choice"][b], x, out)', '_pj_run(st, st[pfx + "_choice"][b], x, out, pfx)')
pj = pj.replace('print(f"[pj] qkv m={b}: "', 'print(f"[{pfx}] qkv m={b}: "')
assert 'st["pj_' not in pj
src = src[:i0] + pj + src[i1:]
# a second instance for the q, k, v rows (prepare + tune next to the full one)
src = rep(src, '    _pj_prepare(st, weights["qkv_gate"])\n', '    _pj_prepare(st, weights["qkv_gate"])\n    _pj_prepare(st, weights["qkv_gate"][:1280], "pja")\n')
src = rep(src, '    _pj_tune(st, weights["qkv_gate"])\n', '    _pj_tune(st, weights["qkv_gate"])\n    _pj_tune(st, weights["qkv_gate"][:1280].contiguous(), "pja")\n')
# kernel_fn: bf16 q,k,v from the proj kernels; ws0 holds only the gate accumulator + counter
src = rep(src, """            qa_n, g_n = T * 1280, T * 1024
            nz2 = nz + qa_n + g_n + 4
            assert nz2 <= st["ws0"].numel()
            ws0 = st["ws0"][:nz2]
            counter = ws0[:nctr].view(torch.int32)
            qkv_bf = ws0[nz:nz + qa_n].view(T, 1280)
            gacc = ws0[nz + qa_n:nz + qa_n + g_n].view(T, 1024)
            gcnt = ws0[nz + qa_n + g_n:nz2].view(torch.int32)
            ext.wgemmc(*st["qkva_c"], data["attn_input"], qkv_bf, qkv_bf, 1280, 1280, 1, _NOZERO[0], 0)""",
          """            g_n = T * 1024
            nz2 = nz + g_n + 4
            assert nz2 <= st["ws0"].numel()
            ws0 = st["ws0"][:nz2]
            counter = ws0[:nctr].view(torch.int32)
            gacc = ws0[nz:nz + g_n].view(T, 1024)
            gcnt = ws0[nz + g_n:nz2].view(torch.int32)
            qkv_bf = torch.empty((T, 1280), device=dev, dtype=torch.bfloat16)
            _pj_qkv(st, data["attn_input"], qkv_bf, "pja")""")
src = rep(src, "ext.wgemmg(*st[\"gate_c\"], data[\"attn_input\"], gacc, attn_pre, og, gcnt, max(32, min(_QGRID, 132 - (n_att + 1) // 2)))",
          "ext.wgemmg(*st[\"gate_c\"], data[\"attn_input\"], gacc, attn_pre, og, gcnt, max(32, min(_QGRID, 132 - n_att)))")
src = re.sub(r'"muse_layer_%s(_attn|_moe|_pj)?"' % OLDTAG, lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', src)
open(OUT, "w").write(src)
print("wrote", OUT)
