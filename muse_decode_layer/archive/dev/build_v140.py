"""v140 = v139 with the gate GEMV's weights loaded only after its dependency wait (v136 H100 timeline: its pre-wait
prefetch of all its tiles ran concurrently with qkv_a and made the q,k,v rows end LATER (12.4 us) than the whole
2304-row qkv (11.9), so the attention started late), and a gate grid that counts 2 attention CTAs per SM for the
q_len-1 kernel (d16/d32: 128 attention CTAs; a 32-CTA gate GEMV took 21-25 us and the attention waited for it)."""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v139.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v140.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v140"
GPREW = sys.argv[4] if len(sys.argv) > 4 else "0"
src = open(SRC).read()
OLDTAG = re.search(r'"muse_layer_(v\d+)_moe"', src).group(1)


def rep(s, old, new, cnt=1):
    assert s.count(old) == cnt, (s.count(old), old[:140])
    return s.replace(old, new)


# wgemmcg: prew from the caller
src = rep(src, "void wgemmcg(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor acc, int64_t grid) {",
          "void wgemmcg(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor acc, int64_t grid, int64_t prew) {")
for tn in ("8", "16", "24", "32"):
    src = rep(src, f"wgemmc_launch<{tn}, 10>(xm, wp, o, o, T, N, K, N, 1, nullptr, 0, 10, eo, es, xr, (int)grid);",
              f"wgemmc_launch<{tn}, 10>(xm, wp, o, o, T, N, K, N, 1, nullptr, 0, (int)prew, eo, es, xr, (int)grid);")
src = rep(src, "void wgemmcg(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor acc, int64_t grid);",
          "void wgemmcg(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor acc, int64_t grid, int64_t prew);")
src = rep(src, """        ext.wgemmcg(*st["gate_c"], data["attn_input"], gacc, max(32, min(_QGRID, 132 - B * Ka * Ca)))""",
          """        per_sm = 2 if L == 1 else 1   # attention CTAs per SM (q_len 1 kernel: 2)
        ext.wgemmcg(*st["gate_c"], data["attn_input"], gacc, max(32, min(_QGRID, 132 - (B * Ka * Ca + per_sm - 1) // per_sm)), _QGPREW)""")
src = rep(src, "_QGRID = int(", f"_QGPREW = int(os.environ.get(\"MUSE_QGPREW\", \"{GPREW}\"))   # gate GEMV weight stages issued before its wait (0: after qkv_a)\n_QGRID = int(")
src = re.sub(r'"muse_layer_%s(_attn|_moe|_pj)?"' % OLDTAG, lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', src)
open(OUT, "w").write(src)
print("wrote", OUT)
