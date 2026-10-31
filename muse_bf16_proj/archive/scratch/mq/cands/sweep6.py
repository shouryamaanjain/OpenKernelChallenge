# H200 sweep 6: mq v16 X3 (abl | 1024) ring-shape exploration around the producer-issue-bound configs (32-row pooler CTAs,
# mq18 qkv) + X3 on the 64-row unpooler / o / qkv S = 3 configs, vs the v107 picks; other shapes: first v107 candidate
import ast, os
_p = "/home/ubuntu/okc-work/muse_bf16_proj/sub_v107.py"
_src = open(_p if os.path.exists(_p) else "/work/muse_bf16_proj/sub_v107.py").read()
_k = _src.index("\nCANDS = {"); _e = _src.index("\n}\n", _k)
_C = ast.literal_eval(_src[_k + len("\nCANDS = "):_e + 2])
MQ_CANDS = {
    ("pooler", 32): [("mq", 4, 1, 8, 8, 3, 1, 1280), ("mq", 4, 1, 8, 4, 6, 1, 1280), ("mq", 4, 1, 12, 4, 6, 1, 1280), ("mq", 4, 1, 8, 8, 2, 1, 1280)],
    ("pooler", 16): [("mq", 2, 1, 8, 8, 4, 1, 1280), ("mq", 2, 1, 8, 8, 3, 1, 1280), ("mq", 2, 1, 8, 4, 6, 1, 1280), ("mq", 2, 1, 12, 4, 6, 1, 1280)],
    ("pooler", 8): [("mq", 1, 1, 8, 8, 3, 1, 1280), ("mq", 1, 1, 8, 8, 4, 1, 1280), ("mq", 1, 1, 8, 4, 6, 1, 1280)],
    ("pooler", 1): [("mq", 1, 1, 8, 8, 3, 1, 1280), ("mq", 1, 1, 8, 8, 4, 1, 1280)],
    ("unpooler", 32): [("mq", 4, 2, 4, 2, 4, 1, 1280), ("mq", 4, 2, 4, 8, 2, 1, 1280), ("mq", 4, 2, 4, 4, 3, 1, 1280)],
    ("unpooler", 16): [("mq", 2, 2, 4, 2, 4, 1, 1280), ("mq", 2, 2, 4, 8, 2, 1, 1280)],
    ("o", 32): [("mq", 4, 2, 4, 2, 4, 1, 1280), ("mq", 4, 2, 4, 4, 3, 1, 1280)],
    ("o", 16): [("mq", 2, 2, 4, 2, 4, 1, 1280)],
    ("qkv_gate", 32): [("mq", 4, 1, 8, 8, 3, 1, 1792), ("mq", 4, 1, 8, 4, 6, 1, 1792), ("mq", 4, 2, 4, 2, 4, 1, 1280, 3), ("mq", 4, 2, 4, 4, 3, 1, 1280, 3)],
    ("qkv_gate", 16): [("mq", 2, 1, 8, 8, 3, 1, 1792), ("mq", 2, 2, 4, 2, 4, 1, 1280, 3)],
    ("qkv_gate", 8): [("mq", 1, 1, 8, 8, 3, 1, 1792), ("mq", 1, 1, 8, 8, 4, 1, 1792)],
    ("qkv_gate", 1): [("mq", 1, 1, 8, 8, 3, 1, 1792)],
}
ONLY = {k: v[:1] for k, v in _C.items() if k not in MQ_CANDS}
