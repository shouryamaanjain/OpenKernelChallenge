"""v422 UNPWQ: the T 9..16 unpooler on muse_bf16_proj's wq kernel (nt 32 tile) instead of rd, via the knob _UNP_RDMAX
(rd for m <= _UNP_RDMAX, wq above; default 16 = rd as before). Local ab209: wq at m = 16 d16 +1.4% (s -2.9, f -2.3 us).
usage: python dev/build_v422.py IN OUT"""
import sys
src_f, dst_f = sys.argv[1], sys.argv[2]
s = open(src_f).read()
old = "    if m <= 16:\n        _uk_mod().rd_run(st[\"uk_rd_units\"], x, out, st[\"uk_rd_esc\"], st[\"uk_KB\"], st[\"uk_base\"], 2, 2, 4, 1, 1, 49)"
assert s.count(old) == 1, s.count(old)
s = s.replace(old, "    if m <= _UNP_RDMAX:   # v422\n        _uk_mod().rd_run(st[\"uk_rd_units\"], x, out, st[\"uk_rd_esc\"], st[\"uk_KB\"], st[\"uk_base\"], 2, 2, 4, 1, 1, 49)")
old2 = "_NOZERO = [None]\n"
assert s.count(old2) == 1
s = s.replace(old2, "_NOZERO = [None]\n_UNP_RDMAX = int(os.environ.get(\"MUSE_UNP_RDMAX\", \"16\"))   # v422: unpooler on rd up to this m, wq above\n")
open(dst_f, "w").write(s)
print(dst_f, len(s.encode()))
