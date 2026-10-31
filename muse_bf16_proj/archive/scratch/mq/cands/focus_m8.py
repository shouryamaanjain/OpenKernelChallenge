import ast, os
_p = "/home/ubuntu/okc-work/muse_bf16_proj/sub_v107.py" if os.path.exists("/home/ubuntu/okc-work/muse_bf16_proj/sub_v107.py") else "/work/muse_bf16_proj/sub_v107.py"
_src = open(_p).read()
_k = _src.index("\nCANDS = {"); _e = _src.index("\n}\n", _k)
_C = ast.literal_eval(_src[_k + len("\nCANDS = "):_e + 2])
MQ_CANDS = {
    ("o", 8): [("mq", 1, 2, 4, 2, 4, 1, 256), ("mq", 1, 2, 4, 4, 4, 1, 256)],
    ("o", 1): [("mq", 1, 2, 4, 2, 4, 1, 256)],
    ("pooler", 8): [("mq", 1, 1, 8, 2, 8, 1, 256), ("mq", 1, 1, 12, 2, 12, 1, 256)],
    ("pooler", 1): [("mq", 1, 1, 8, 2, 8, 1, 256)],
}
FOCUS = set(MQ_CANDS)
ONLY = {k: v[:1] for k, v in _C.items() if k not in FOCUS}
