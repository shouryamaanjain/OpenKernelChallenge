#!/bin/bash
# Tonight's H200 A/B checks (run at/after 16:00 UTC only). Records job ids in scratch/digest/jobs_nov3.txt
cd /home/ubuntu/okc-work/muse_attention_decode
out=scratch/digest/jobs_nov3.txt
echo "# $(date -u)" >> $out
H=$(date -u +%H); if [ "$H" -lt 16 ]; then echo "refusing: before 16:00 UTC"; exit 1; fi
for f in "$@"; do
  r=$(timeout 120 okc check $f --no-wait --json 2>&1)
  job=$(echo "$r" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('job_id') or d.get('id') or d.get('job') or '')" 2>/dev/null)
  echo "check $f $job" | tee -a $out
  [ -z "$job" ] && echo "RAW: $r" | head -5 | tee -a $out
  sleep 8
done
