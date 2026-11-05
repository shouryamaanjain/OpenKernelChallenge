#!/usr/bin/env python3
"""Layer patch CTH: wgemmc copies 12,288 B of 12-bit data + 16 B of tile header (12,304 B) per unit instead of
12,288 + 128 B (12,416). Only the header's first 4 bytes (the window base, read by ct_decode / ct_decode_s at
tile + CT_DATA) are used; the in-memory tile layout (_ct_compress, CT_GSTRIDE 13,312) is unchanged. -0.9% pooler bytes
(-516 KB per call at every T <= 32 load). usage: dl_cthdr_patch.py BASE OUT [--rename SFX]"""
import sys
base, out = sys.argv[1], sys.argv[2]
rename = sys.argv[sys.argv.index("--rename") + 1] if "--rename" in sys.argv else ""
s = open(base).read()
a = "constexpr int CT_DATA = 12288, CT_BYTES = CT_DATA + 128, CT_SLOT = 13312, CT_GSTRIDE = 13312;"
assert s.count(a) == 1
s = s.replace(a, "constexpr int CT_DATA = 12288, CT_BYTES = CT_DATA + 16, CT_SLOT = 13312, CT_GSTRIDE = 13312;")
if rename:
    s = s.replace('load_inline("muse_layer_v384", ', 'load_inline("muse_layer_v384%s", ' % rename, 1)
compile(s, out, "exec")
open(out, "w").write(s)
print(out, len(s.encode()), "bytes (%+d)" % (len(s.encode()) - len(open(base).read().encode())))
