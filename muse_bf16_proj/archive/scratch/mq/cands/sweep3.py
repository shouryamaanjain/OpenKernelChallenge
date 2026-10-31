# H200 sweep 3 (check run): mq v14 cluster-pair (S = 2, x halved) pooler configs + big-slot qkv S = 3 vs the v107 picks;
# every other shape keeps only its first v107 candidate (short tuning, small compile)
import ast, os
_p = "/home/ubuntu/okc-work/muse_bf16_proj/sub_v107.py"
_src = open(_p if os.path.exists(_p) else "/work/muse_bf16_proj/sub_v107.py").read()
_k = _src.index("\nCANDS = {"); _e = _src.index("\n}\n", _k)
_C = ast.literal_eval(_src[_k + len("\nCANDS = "):_e + 2])
FOCUS = {("pooler", 32), ("pooler", 16), ("qkv_gate", 32), ("qkv_gate", 16)}
MQ_CANDS = {
    ("pooler", 32): [("mq", 4, 1, 8, 8, 3, 1, 256), ("mq", 4, 2, 4, 2, 4, 1, 256, 2), ("mq", 4, 2, 4, 4, 3, 1, 256, 2), ("mq", 4, 2, 4, 8, 2, 1, 256, 2), ("mq", 4, 2, 6, 2, 6, 1, 256, 2)],
    ("pooler", 16): [("mq", 2, 1, 8, 8, 4, 1, 256), ("mq", 2, 2, 4, 2, 4, 1, 256, 2), ("mq", 2, 2, 4, 4, 3, 1, 256, 2), ("mq", 2, 2, 4, 8, 2, 1, 256, 2)],
    ("qkv_gate", 32): [("mq", 4, 2, 4, 2, 4, 1, 256, 3), ("mq", 4, 2, 4, 4, 3, 1, 256, 3), ("mq", 4, 2, 4, 8, 2, 1, 256, 3)],
    ("qkv_gate", 16): [("mq", 2, 2, 4, 2, 4, 1, 256, 3), ("mq", 2, 2, 4, 4, 3, 1, 256, 3), ("mq", 2, 2, 4, 8, 2, 1, 256, 3)],
}
ONLY = {k: v[:1] for k, v in _C.items() if k not in FOCUS}
