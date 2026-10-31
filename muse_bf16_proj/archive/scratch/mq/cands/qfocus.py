# local focused sweep: mq v13 (cluster arrive/wait split) for qkv m = 16 / 32 (S = 3) vs the v107 picks; other shapes 1 candidate
import ast, os
_p = "/home/ubuntu/okc-work/muse_bf16_proj/sub_v107.py"
_src = open(_p if os.path.exists(_p) else "/work/muse_bf16_proj/sub_v107.py").read()
_k = _src.index("\nCANDS = {"); _e = _src.index("\n}\n", _k)
_C = ast.literal_eval(_src[_k + len("\nCANDS = "):_e + 2])
FOCUS = {("qkv_gate", 32), ("qkv_gate", 16)}
MQ_CANDS = {
    ("qkv_gate", 32): [("mq", 4, 2, 4, 2, 4, 1, 256, 3), ("mq", 4, 2, 4, 2, 6, 1, 256, 3), ("mq", 4, 2, 4, 4, 4, 1, 256, 3), ("mq", 4, 1, 8, 8, 3, 1, 768)],
    ("qkv_gate", 16): [("mq", 2, 2, 4, 2, 4, 1, 256, 3), ("mq", 2, 2, 4, 2, 6, 1, 256, 3), ("mq", 2, 1, 8, 8, 3, 1, 768)],
}
ONLY = {k: v[:1] for k, v in _C.items() if k not in FOCUS}
