# v274 = v273 + the decoupled paced pre-wait prefetch ON at T <= 8 only (H200 ab88 / ab89, same-run A/Bs, two
# replicates: o-proj cap 2 + pooler cap 4 -> d1 +1.29 / +1.52 / +1.58%, v1 +0.59 / +0.83%, but d16 / d32 -0.3%):
# _OPDEC8 / _OPCAP8 / _PDEC8 / _PCAP8 apply for T <= 8, the old knobs (_OPDEC / _OPCAP / _PDEC / _PCAP, default off)
# above that.
# usage: python build_v274.py sub_v273.py sub_v274.py
import sys

SRC, DST = sys.argv[1], sys.argv[2]
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:160])
    s = s.replace(old, new)


rep("""_PDEC = int(os.environ.get("MUSE_PDEC", "0"))     # v273: same for the pooler (_PCAP)""",
    """_PDEC = int(os.environ.get("MUSE_PDEC", "0"))     # v273: same for the pooler (_PCAP)
_OPDEC8 = int(os.environ.get("MUSE_OPDEC8", "1"))   # v274: T <= 8 values (H200 ab88 / ab89: d1 +1.3..1.6%, v1 +0.6..0.8%)
_OPCAP8 = int(os.environ.get("MUSE_OPCAP8", "2"))
_PDEC8 = int(os.environ.get("MUSE_PDEC8", "1"))
_PCAP8 = int(os.environ.get("MUSE_PCAP8", "4"))


def _opc_field(T):
    \"\"\"v274: the o-proj's cap field (prew bits 8-15: cap | 128 = decoupled) for T tokens\"\"\"
    dec, cap = (_OPDEC8, _OPCAP8) if T <= 8 else (_OPDEC, _OPCAP)
    return cap | (128 if (dec and cap) else 0)


def _pc_field(T):
    \"\"\"v274: the pooler's cap field for T tokens\"\"\"
    dec, cap = (_PDEC8, _PCAP8) if T <= 8 else (_PDEC, _PCAP)
    return cap | (128 if (dec and cap) else 0)""")
rep("((_OPCAP | (128 if (_OPDEC and _OPCAP) else 0)) << 8)", "(_opc_field(T) << 8)", 3)
rep("((_PCAP | (128 if (_PDEC and _PCAP) else 0)) << 8)", "(_pc_field(T) << 8)", 1)
s = s.replace('"muse_layer_v273"', '"muse_layer_v274"').replace('"muse_layer_v273_attn"', '"muse_layer_v274_attn"')
s = s.replace('"muse_layer_v273_px"', '"muse_layer_v274_px"').replace('"muse_layer_v273_m8"', '"muse_layer_v274_m8"')
open(DST, "w").write(s)
print("wrote", DST, len(s))
