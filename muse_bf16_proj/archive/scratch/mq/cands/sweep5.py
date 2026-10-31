# H200 sweep 5: mq v16 X3 (abl 1024: one 3D TMA copy per slot for x instead of Q 2D copies; the single producer thread
# issues one copy per ~80-145 clk, too slow for 1 + Q copies per slot at the H200 stream rate) next to the identical
# 2D-x configs (abl 256), at m = 16 / 32, vs the v107 picks; other shapes keep only their first v107 candidate
import ast, os
_p = "/home/ubuntu/okc-work/muse_bf16_proj/sub_v107.py"
_src = open(_p if os.path.exists(_p) else "/work/muse_bf16_proj/sub_v107.py").read()
_k = _src.index("\nCANDS = {"); _e = _src.index("\n}\n", _k)
_C = ast.literal_eval(_src[_k + len("\nCANDS = "):_e + 2])
FOCUS = {("pooler", 32), ("unpooler", 32), ("pooler", 16), ("unpooler", 16), ("o", 32), ("qkv_gate", 32), ("qkv_gate", 16)}
def _x3(c):
    return c[:7] + (c[7] | 1024,) + c[8:]
_base = {
    ("pooler", 32): [("mq", 4, 1, 8, 2, 8, 1, 256), ("mq", 4, 1, 8, 8, 3, 1, 256), ("mq", 4, 1, 8, 4, 4, 1, 256)],
    ("unpooler", 32): [("mq", 4, 2, 4, 2, 4, 1, 256), ("mq", 4, 2, 4, 8, 2, 1, 256)],
    ("pooler", 16): [("mq", 2, 1, 8, 2, 8, 1, 256), ("mq", 2, 1, 8, 8, 4, 1, 256)],
    ("unpooler", 16): [("mq", 2, 2, 4, 2, 4, 1, 256)],
    ("o", 32): [("mq", 4, 2, 4, 2, 4, 1, 256)],
    ("qkv_gate", 32): [("mq", 4, 2, 4, 2, 4, 1, 256, 3)],
    ("qkv_gate", 16): [("mq", 2, 2, 4, 2, 4, 1, 256, 3)],
}
MQ_CANDS = {k: v + [_x3(c) for c in v] for k, v in _base.items()}
ONLY = {k: v[:1] for k, v in _C.items() if k not in FOCUS}
