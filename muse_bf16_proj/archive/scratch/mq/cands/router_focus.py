# local router sweep: router shapes keep all candidates; other shapes 1 candidate; no mq
import ast, os
_p = "/home/ubuntu/okc-work/muse_bf16_proj/sub_v107.py" if os.path.exists("/home/ubuntu/okc-work/muse_bf16_proj/sub_v107.py") else "/work/muse_bf16_proj/sub_v107.py"
_src = open(_p).read()
_k = _src.index("\nCANDS = {"); _e = _src.index("\n}\n", _k)
_C = ast.literal_eval(_src[_k + len("\nCANDS = "):_e + 2])
MQ_CANDS = {}
ONLY = {k: v[:1] for k, v in _C.items() if k[0] != "router"}
