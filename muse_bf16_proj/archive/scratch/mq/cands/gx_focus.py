import ast, os
_p = "/home/ubuntu/okc-work/muse_bf16_proj/scratch/mq/sub_v107zg.py" if os.path.exists("/home/ubuntu/okc-work/muse_bf16_proj/scratch/mq/sub_v107zg.py") else "/work/muse_bf16_proj/scratch/mq/sub_v107zg.py"
_src = open(_p).read()
_k = _src.index("\nCANDS = {"); _e = _src.index("\n}\n", _k)
_C = ast.literal_eval(_src[_k + len("\nCANDS = "):_e + 2])
MQ_CANDS = {}
FOCUS = {("pooler", 128), ("qkv_gate", 128)}
ONLY = {k: v[:1] for k, v in _C.items() if k not in FOCUS}
