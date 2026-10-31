# local focused sweep (mq v9): m = 16 / 32 shapes; other shapes keep one candidate
import ast, os
_p = "/home/ubuntu/okc-work/muse_bf16_proj/sub_v107.py" if os.path.exists("/home/ubuntu/okc-work/muse_bf16_proj/sub_v107.py") else "/work/muse_bf16_proj/sub_v107.py"
_src = open(_p).read()
_k = _src.index("\nCANDS = {"); _e = _src.index("\n}\n", _k)
_C = ast.literal_eval(_src[_k + len("\nCANDS = "):_e + 2])
MQ_CANDS = {
    ("unpooler", 32): [("mq", 4, 2, 4, 2, 4, 1, 256), ("mq", 4, 2, 6, 2, 6, 1, 256), ("mq", 4, 2, 4, 2, 6, 1, 256)],
    ("pooler", 32): [("mq", 4, 1, 12, 2, 6, 1, 256), ("mq", 4, 1, 8, 2, 4, 1, 256), ("mq", 4, 1, 12, 2, 12, 1, 256)],
    ("qkv_gate", 32): [("mq", 4, 2, 4, 2, 4, 1, 256, 3)],
    ("o", 32): [("mq", 4, 2, 4, 2, 4, 1, 256), ("mq", 4, 2, 4, 2, 6, 1, 256)],
    ("unpooler", 16): [("mq", 2, 2, 4, 2, 4, 1, 256), ("mq", 2, 2, 6, 2, 6, 1, 256)],
    ("pooler", 16): [("mq", 2, 1, 12, 2, 6, 1, 256), ("mq", 2, 1, 8, 2, 8, 1, 256)],
    ("qkv_gate", 16): [("mq", 2, 2, 4, 2, 4, 1, 256, 3)],
    ("o", 16): [("mq", 2, 2, 4, 2, 4, 1, 256)],
}
FOCUS = set(MQ_CANDS)
ONLY = {k: v[:1] for k, v in _C.items() if k not in FOCUS}
