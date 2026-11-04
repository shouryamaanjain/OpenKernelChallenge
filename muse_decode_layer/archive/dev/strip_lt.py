"""Free ~KBs for a final: drop the in-prepare cuBLASLt search (_lt_search_cands), dead at the default MUSE_LT_SEARCH=0.
The pinned / grafted candidate timing in _lt_tune is unchanged. usage: python3 dev/strip_lt.py IN OUT"""
import sys

src, out = sys.argv[1], sys.argv[2]
s = open(src).read()
a = s.index("\ndef _lt_search_cands(")
b = s.index("\ndef _lt_tune(", a)
s = s[:a] + "\n" + s[b:]
old = """        if _LT_SEARCH and _time.time() < t_end:
            try:
                searched = _lt_search_cands(ext, nm, T, st, dev, t_end, flush)
            except Exception as e_:
                print(f"lt search {nm} T={T}: {type(e_).__name__}: {str(e_)[:80]}", flush=True)
                searched = []
"""
assert s.count(old) == 1
s = s.replace(old, "")
compile(s, out, "exec")
open(out, "w").write(s)
print("wrote", out, len(s.encode()))
