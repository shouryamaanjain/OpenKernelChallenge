# local focused sweep: mq ring depths vs current picks at m = 16 / 32 (pooler, unpooler, o); other shapes 1 candidate
import ast, re
_src = open("/home/ubuntu/okc-work/muse_bf16_proj/sub_v107.py").read() if __import__("os").path.exists("/home/ubuntu/okc-work/muse_bf16_proj/sub_v107.py") else open("/work/muse_bf16_proj/sub_v107.py").read()
_k = _src.index("\nCANDS = {"); _e = _src.index("\n}\n", _k)
_C = ast.literal_eval(_src[_k + len("\nCANDS = "):_e + 2])
FOCUS = {("unpooler", 32), ("pooler", 32), ("unpooler", 16), ("pooler", 16), ("o", 32), ("o", 16)}
MQ_CANDS = {
    ("unpooler", 32): [("mq", 4, 2, 4, 2, 3, 1, 256), ("mq", 4, 2, 4, 2, 4, 1, 256), ("mq", 4, 2, 4, 2, 6, 1, 256), ("mq", 4, 2, 6, 2, 4, 1, 256), ("mq", 4, 2, 4, 1, 6, 1, 256)],
    ("pooler", 32): [("mq", 4, 1, 12, 2, 4, 1, 256), ("mq", 4, 1, 12, 2, 6, 1, 256), ("mq", 4, 1, 12, 2, 9, 1, 256), ("mq", 4, 1, 8, 2, 6, 1, 256)],
    ("o", 32): [("mq", 4, 2, 4, 2, 3, 1, 256), ("mq", 4, 2, 4, 2, 5, 1, 256)],
    ("unpooler", 16): [("mq", 2, 2, 4, 2, 4, 1, 256), ("mq", 2, 2, 4, 2, 6, 1, 256), ("mq", 2, 2, 6, 2, 5, 1, 256)],
    ("pooler", 16): [("mq", 2, 1, 12, 2, 5, 1, 256), ("mq", 2, 1, 12, 2, 8, 1, 256), ("mq", 2, 1, 8, 2, 8, 1, 256)],
    ("o", 16): [("mq", 2, 2, 4, 2, 4, 1, 256), ("mq", 2, 2, 4, 2, 6, 1, 256)],
}
ONLY = {k: v[:1] for k, v in _C.items() if k not in FOCUS}
