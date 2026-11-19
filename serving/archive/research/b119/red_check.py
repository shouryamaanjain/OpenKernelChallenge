"""b119: exit 0 (print RED) if a status line shows a failure of the ladder, else exit 1."""
import re
import sys

line = sys.stdin.read()
bad = re.search(r"exceptions [1-9]|OOM [1-9]|tracebacks( before stop)? [1-9]|HUNG|hung [1-9]|LAUNCH FAILED|"
                r"ANSWERS a vs [bcd]: FAIL|ANSWERS b vs c: FAIL|KV CONTENT FAIL|KV PAIR FAIL|RANKS[^;]*DIFFER|"
                r"client exit [1-9]", line)
for m in re.finditer(r" (\d+) of (\d+) (rungs|rounds) clean", line):
    if m.group(1) != m.group(2):
        bad = True
sys.exit(0 if bad else 1)
