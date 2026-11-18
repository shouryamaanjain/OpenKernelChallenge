#!/usr/bin/env python3
"""Change 2 of PL9q11: BF16 experts by expert from 4,096 rows (was 8,192), comment with the measured numbers.
    change2.py TREE "second comment line (after '# ')" """
import sys

path = f"{sys.argv[1].rstrip('/')}/python/sglang/srt/models/muse_spark.py"
old = """# From here an eager SP pass runs BF16 experts by expert. Measured on an H100 against
# the fused kernel: time x0.73 at 8,192 rows, x0.61 at 16,384.
_SP_SORTED_BF16_MIN_TOKENS = 8192
"""
new = f"""# From here an eager SP pass runs BF16 experts by expert. Measured on an H100 against
# {sys.argv[2]}
_SP_SORTED_BF16_MIN_TOKENS = 4096
"""
assert len(new.splitlines()[1]) <= 92, new.splitlines()[1]
text = open(path).read()
assert text.count(old) == 1, "expected the PL9q9 / 6b text once"
open(path, "w").write(text.replace(old, new))
print("change 2 applied:", new.splitlines()[1])
