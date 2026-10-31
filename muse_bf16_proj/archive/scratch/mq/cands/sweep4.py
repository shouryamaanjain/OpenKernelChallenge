# H200 sweep 4 (follow-up if sweep3's pooler S = 2 wins): unpooler m = 16 / 32 with 128-row CTAs x S = 2 cluster pairs
# (NRG 4, P 2: 8 consumer warps, 128 CTAs, half the x per CTA of the S = 1 configs) vs the probe's S = 1 configs and
# the v107 picks (Q = 8 with 128-row CTAs exceeds shared memory); every other shape keeps only its first v107 candidate (short tuning, small compile)
import ast, os
_p = "/home/ubuntu/okc-work/muse_bf16_proj/sub_v107.py"
_src = open(_p if os.path.exists(_p) else "/work/muse_bf16_proj/sub_v107.py").read()
_k = _src.index("\nCANDS = {"); _e = _src.index("\n}\n", _k)
_C = ast.literal_eval(_src[_k + len("\nCANDS = "):_e + 2])
FOCUS = {("unpooler", 32), ("unpooler", 16)}
MQ_CANDS = {
    ("unpooler", 32): [("mq", 4, 2, 4, 2, 4, 1, 256), ("mq", 4, 4, 2, 2, 4, 1, 256, 2), ("mq", 4, 4, 2, 2, 6, 1, 256, 2), ("mq", 4, 4, 2, 4, 3, 1, 256, 2)],
    ("unpooler", 16): [("mq", 2, 2, 4, 2, 4, 1, 256), ("mq", 2, 4, 2, 2, 4, 1, 256, 2), ("mq", 2, 4, 2, 4, 3, 1, 256, 2), ("mq", 2, 4, 2, 2, 6, 1, 256, 2)],
}
ONLY = {k: v[:1] for k, v in _C.items() if k not in FOCUS}
