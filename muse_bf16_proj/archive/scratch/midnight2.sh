#!/bin/bash
# Oct 28 00:00 UTC: the night's H200 checks (scratch/midnight_list.txt), then the scored runs v91 (frozen copy) and v88,
# spaced 8 s apart with retries on the 429 rate limit; logs every job id
cd /home/ubuntu/okc-work/muse_bf16_proj
while [ "$(date -u +%Y-%m-%d)" != "2026-10-28" ]; do sleep 20; done
sleep 15
sub() {   # sub check|submit file
  for i in $(seq 1 30); do
    o=$(timeout 180 okc $1 "$2" --no-wait --json 2>&1)
    if echo "$o" | grep -q -E '429|rate limit|Too Many'; then echo "   429, retry $i"; sleep $((25 + RANDOM % 15)); continue; fi
    echo "$o" | tail -4
    break
  done
  sleep 8
}
for f in $(cat scratch/midnight_list.txt); do
  echo "== check $f $(date -u +%T)"; sub check "$f"
done
echo "== submit scratch/sub_v91_frozen.py $(date -u +%T)"; sub submit scratch/sub_v91_frozen.py
echo "== submit sub_v88.py $(date -u +%T)"; sub submit sub_v88.py
date -u
