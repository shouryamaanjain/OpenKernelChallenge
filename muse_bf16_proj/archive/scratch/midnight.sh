#!/bin/bash
# Oct 28 00:00 UTC: submit the night's H200 checks + the v88 scored run (no wait), log the job ids
cd /home/ubuntu/okc-work/muse_bf16_proj
while [ "$(date -u +%Y-%m-%d)" != "2026-10-28" ]; do sleep 30; done
sleep 20
LIST=$(cat scratch/midnight_list.txt)
for f in $LIST; do
  echo "== check $f"
  timeout 120 okc check "$f" --no-wait --json 2>&1 | tail -4
done
echo "== submit sub_v88.py"
timeout 120 okc submit sub_v88.py --no-wait --json 2>&1 | tail -4
date -u
