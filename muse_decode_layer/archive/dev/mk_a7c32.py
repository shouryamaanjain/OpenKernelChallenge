# Layer knob (attention session): MUSE_A7C32 (default 0 = today). bit 1: A7 launch carveout = _QCARVE at L = 1 sliding B > 16 (d32 s);
# bit 2: the T 17-32 qkv wq kernel (QWQ path) also gets _QCARVE at L = 1 sliding (so A7 can co-reside with it under PDL).
# (A7's pre-wait K/V gather PDLKV is already ON at B >= 17: tma bit 17 DISABLES it, set for B < _A7_PDLKV_MINB 17.)
# Python-only (no CUDA source change). usage: python3 mk_a7c32.py <in.py> <out.py>
import sys
s = open(sys.argv[1]).read(); n0 = len(s)
def rep(old, new, count=1):
    global s
    n = s.count(old); assert n == count, (n, old[:120]); s = s.replace(old, new)
rep('_A7_CARVE1 = int(os.environ.get("MUSE_A7_CARVE1", "1"))\n',
    '_A7_CARVE1 = int(os.environ.get("MUSE_A7_CARVE1", "1"))\n_A7C32 = int(os.environ.get("MUSE_A7C32", "0"))\n')
rep("        _A7_CARVE_NOW[0] = _QCARVE if (_A7_CARVE1 and B == 1 and L == 1 and not window and _QRD) else -1\n",
    "        _A7_CARVE_NOW[0] = _QCARVE if ((_A7_CARVE1 and B == 1 and L == 1 and not window and _QRD) or ((_A7C32 & 1) and L == 1 and window and B > 16)) else -1\n")
rep("            if _QWQ and _QWQ <= T <= 32 and \"uk_qwq_units\" in st:\n"
    "                _uk_mod().wq_run(st[\"uk_qwq_units\"], data[\"attn_input\"], qkv_bf, st[\"uk_qwq_esc\"], st[\"uk_q_KB\"], st[\"uk_q_base\"], 32, 1, 3, 16, 16,\n"
    "                                 st[\"uk_qwq_dbg\"], (1 << 16) | (4 << 20) | (1 << 24))\n",
    "            if _QWQ and _QWQ <= T <= 32 and \"uk_qwq_units\" in st:\n"
    "                if (_A7C32 & 2) and L == 1 and window:\n"
    "                    _uk_mod().uk_set_carve(_QCARVE)\n"
    "                _uk_mod().wq_run(st[\"uk_qwq_units\"], data[\"attn_input\"], qkv_bf, st[\"uk_qwq_esc\"], st[\"uk_q_KB\"], st[\"uk_q_base\"], 32, 1, 3, 16, 16,\n"
    "                                 st[\"uk_qwq_dbg\"], (1 << 16) | (4 << 20) | (1 << 24))\n"
    "                if (_A7C32 & 2) and L == 1 and window:\n"
    "                    _uk_mod().uk_set_carve(-1)\n")
open(sys.argv[2], "w").write(s); print("wrote", sys.argv[2], len(s), "delta", len(s) - n0)
