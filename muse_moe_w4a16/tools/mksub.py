"""Make a clean submission from a source file with compile-time options baked in as #defines.
usage: python tools/mksub.py src.py out.py NAME [DEFINE ...]   (e.g. MOE_SUSP MOE_STAG STAG_A_NS=450)"""
import sys
src, out, name = sys.argv[1], sys.argv[2], sys.argv[3]
defs = sys.argv[4:]
s = open(src).read()
anchor = "#include <stdint.h>\n"
assert s.count(anchor) >= 1
lines = "".join(f"#define {d.replace('=', ' ', 1)}\n" for d in defs)
s = s.replace(anchor, anchor + lines, 1)
import re
s = re.sub(r'load_inline\("muse_moe_[A-Za-z0-9_]+"', f'load_inline("{name}"', s)
assert "EXTRA_FLAGS = []" in s
open(out, 'w').write(s)
print('wrote', out, 'with', defs)
