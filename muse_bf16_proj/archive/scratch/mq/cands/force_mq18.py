# H200 probe (check run): v107 + robust z13 router + GX pooler m=128 + mq v11 at m = 8 / 16 / 32 (small and big W copies) + timelines
MQ_CANDS = {
    ("pooler", 32): [("mq", 4, 1, 8, 2, 8, 1, 256), ("mq", 4, 1, 12, 2, 12, 1, 256), ("mq", 4, 1, 8, 8, 3, 1, 256), ("mq", 4, 1, 8, 4, 4, 1, 256)],
    ("unpooler", 32): [("mq", 4, 2, 4, 2, 4, 1, 256), ("mq", 4, 2, 6, 2, 6, 1, 256), ("mq", 4, 2, 4, 8, 2, 1, 256), ("mq", 4, 2, 4, 4, 3, 1, 256)],
    ("pooler", 16): [("mq", 2, 1, 8, 2, 8, 1, 256), ("mq", 2, 1, 12, 2, 12, 1, 256), ("mq", 2, 1, 8, 8, 4, 1, 256)],
    ("unpooler", 16): [("mq", 2, 2, 4, 2, 4, 1, 256), ("mq", 2, 2, 6, 2, 6, 1, 256), ("mq", 2, 2, 4, 8, 2, 1, 256)],
    ("o", 32): [("mq", 4, 2, 4, 2, 4, 1, 256), ("mq", 4, 2, 4, 2, 8, 1, 256)],
    ("o", 16): [("mq", 2, 2, 4, 2, 4, 1, 256), ("mq", 2, 2, 4, 2, 8, 1, 256)],
    ("pooler", 8): [("mq", 1, 1, 8, 2, 8, 1, 256)],
    ("pooler", 1): [("mq", 1, 1, 8, 2, 8, 1, 256)],
    ("qkv_gate", 32): [("mq", 4, 2, 4, 2, 4, 1, 256, 3), ("mq", 4, 1, 8, 8, 3, 1, 768)],
    ("qkv_gate", 16): [("mq", 2, 2, 4, 2, 4, 1, 256, 3), ("mq", 2, 1, 8, 8, 3, 1, 768)],
    ("qkv_gate", 8): [("mq", 1, 1, 8, 8, 3, 1, 768)],
    ("qkv_gate", 1): [("mq", 1, 1, 8, 8, 3, 1, 768)],
}
TL = [("pooler", 32, ("mq", 4, 1, 8, 2, 8, 1, 320)), ("unpooler", 32, ("mq", 4, 2, 4, 2, 4, 1, 320)), ("unpooler", 32, ("mq", 4, 2, 4, 8, 2, 1, 320))]

DROP = {("qkv_gate", 128): [("wqx", 4, 3, 6, 134610944)]}

import ast as _ast, os as _os
_p = "/work/muse_bf16_proj/scratch/mq/sub_v107zg.py" if _os.path.exists("/work/muse_bf16_proj/scratch/mq/sub_v107zg.py") else "/home/ubuntu/okc-work/muse_bf16_proj/scratch/mq/sub_v107zg.py"
_src = open(_p).read(); _k = _src.index("\nCANDS = {"); _e = _src.index("\n}\n", _k)
_C = _ast.literal_eval(_src[_k + len("\nCANDS = "):_e + 2])
ONLY = {k: v[:1] for k, v in _C.items()}
ONLY[("qkv_gate", 32)] = [("mq", 4, 1, 8, 8, 3, 1, 768)]
ONLY[("qkv_gate", 16)] = [("mq", 2, 1, 8, 8, 3, 1, 768)]
ONLY[("qkv_gate", 8)] = [("mq", 1, 1, 8, 8, 3, 1, 768)]
ONLY[("qkv_gate", 1)] = [("mq", 1, 1, 8, 8, 3, 1, 768)]
