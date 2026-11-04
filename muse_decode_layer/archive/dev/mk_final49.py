"""Build a final candidate from sub_f48xp.py (v491 + final48x knobs) with knob-default overrides.
usage: python3 dev/mk_final49.py OUT.py KNOB=VALUE ...   e.g. python3 dev/mk_final49.py sub_final49.py PCAP1=2 A_PQ0_B1=1
Each KNOB names a module global _KNOB whose line reads: _KNOB = int(os.environ.get("MUSE_KNOB", "<default>")) ..."""
import re, sys

out, kv = sys.argv[1], sys.argv[2:]
s = open("sub_f48xp.py").read()
for a in kv:
    k, v = a.split("=")
    pat = re.compile(r'^(_%s = int\(os\.environ\.get\("MUSE_%s", ")([^"]*)("\)\))' % (k, k), re.M)
    m = pat.findall(s)
    assert len(m) == 1, (k, len(m))
    s = pat.sub(lambda mm: mm.group(1) + v + mm.group(3), s)
open(out, "w").write(s)
n = len(s.encode())
assert n < 1_000_000, n
print(out, n, "bytes;", " ".join(kv))
