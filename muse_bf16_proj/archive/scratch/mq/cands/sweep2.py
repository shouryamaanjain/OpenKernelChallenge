# H200 sweep 2 (check run, 2nd in the window): mq v14 ring / phase variants at m = 16 / 32 vs the v107 picks;
# every other shape keeps only its first v107 candidate (short tuning, small compile)
import ast, os
_p = "/home/ubuntu/okc-work/muse_bf16_proj/sub_v107.py"
_src = open(_p if os.path.exists(_p) else "/work/muse_bf16_proj/sub_v107.py").read()
_k = _src.index("\nCANDS = {"); _e = _src.index("\n}\n", _k)
_C = ast.literal_eval(_src[_k + len("\nCANDS = "):_e + 2])
FOCUS = {("pooler", 32), ("unpooler", 32), ("pooler", 16), ("unpooler", 16), ("o", 32), ("o", 16), ("qkv_gate", 32), ("qkv_gate", 16)}
MQ_CANDS = {
    ("pooler", 32): [("mq", 4, 1, 8, 2, 8, 1, 256), ("mq", 4, 1, 12, 2, 12, 1, 256), ("mq", 4, 1, 8, 4, 4, 1, 256), ("mq", 4, 1, 12, 4, 6, 1, 256), ("mq", 4, 1, 12, 2, 6, 1, 256)],
    ("unpooler", 32): [("mq", 4, 2, 4, 2, 4, 1, 256), ("mq", 4, 2, 6, 2, 6, 1, 256), ("mq", 4, 2, 4, 4, 3, 1, 256), ("mq", 4, 2, 6, 2, 9, 1, 256), ("mq", 4, 2, 4, 8, 2, 1, 256)],
    ("pooler", 16): [("mq", 2, 1, 8, 2, 8, 1, 256), ("mq", 2, 1, 12, 2, 12, 1, 256), ("mq", 2, 1, 12, 4, 6, 1, 256)],
    ("unpooler", 16): [("mq", 2, 2, 4, 2, 4, 1, 256), ("mq", 2, 2, 6, 2, 6, 1, 256), ("mq", 2, 2, 6, 2, 9, 1, 256)],
    ("o", 32): [("mq", 4, 2, 4, 2, 4, 1, 256), ("mq", 4, 2, 6, 2, 6, 1, 256), ("mq", 4, 2, 4, 2, 8, 1, 256)],
    ("o", 16): [("mq", 2, 2, 4, 2, 4, 1, 256), ("mq", 2, 2, 6, 2, 6, 1, 256), ("mq", 2, 2, 4, 2, 8, 1, 256)],
    ("qkv_gate", 32): [("mq", 4, 2, 4, 2, 4, 1, 256, 3), ("mq", 4, 2, 6, 2, 6, 1, 256, 3), ("mq", 4, 2, 4, 4, 3, 1, 256, 3), ("mq", 4, 2, 6, 2, 9, 1, 256, 3)],
    ("qkv_gate", 16): [("mq", 2, 2, 4, 2, 4, 1, 256, 3), ("mq", 2, 2, 6, 2, 6, 1, 256, 3)],
}
ONLY = {k: v[:1] for k, v in _C.items() if k not in FOCUS}
