# v432 ETT: bnd4 #1 early trigger (pooler launched during bnd4, _PREW_E pre-wait stages) for T up to _BND4_ETT (was 8),
# and the pooler's pre-wait cap / decoupled-issue fields (_PDEC8 / _PCAP8) up to _PC8T (was 8).
import sys
src, out = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old[:80], s.count(old))
    s = s.replace(old, new)
rep("    dec, cap = (_PDEC8, _PCAP8) if T <= 8 else (_PDEC, _PCAP)", "    dec, cap = (_PDEC8, _PCAP8) if T <= _PC8T else (_PDEC, _PCAP)")
rep('_BND4_ET = int(os.environ.get("MUSE_BND4_ET", "1"))\n',
    '_BND4_ET = int(os.environ.get("MUSE_BND4_ET", "1"))\n'
    '_BND4_ETT = int(os.environ.get("MUSE_BND4_ETT", "8"))   # v432: bnd4 #1 early trigger + _PREW_E up to this T\n'
    '_PC8T = int(os.environ.get("MUSE_PC8T", "8"))   # v432: pooler _PDEC8 / _PCAP8 fields up to this T\n')
rep("st[\"nozb\"][:0], 2 | (16 if (_BND4_ET and T <= 8) else 0))", "st[\"nozb\"][:0], 2 | (16 if (_BND4_ET and T <= _BND4_ETT) else 0))")
rep("(_PREW_E if (_BND4_ET and T <= 8) else _PREW)", "(_PREW_E if (_BND4_ET and T <= _BND4_ETT) else _PREW)")
open(out, "w").write(s)
print(out, len(s.encode()))
