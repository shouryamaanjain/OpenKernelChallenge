#!/bin/bash
# summarize every finished lab (labgeo per lab, plus depth / aggbw / itemkinds lines)
cd /home/ubuntu/okc-work/muse_moe_w4a16
for n in "$@"; do
  f=$(ls -t profiles/sub_lab$n.*.log 2>/dev/null | head -1)
  [ -z "$f" ] && { echo "lab$n: no log yet"; continue; }
  echo "=== lab$n ($f)"
  python3 tools/labgeo.py "$f"
  grep -E "^depth|lab: builds|failed|ERR" "$f" | head -12
done
