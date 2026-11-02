#!/bin/bash
# Tonight's core H200 batch (run at/after 16:00 UTC only). Records job ids in scratch/digest/jobs_nov2.txt
cd /home/ubuntu/okc-work/muse_attention_decode
out=scratch/digest/jobs_nov2.txt
echo "# $(date -u)" >> $out
for item in "check sub_ab118.py" "check sub_probe38.py" "check sub_ab118b.py" "submit sub_v499.py" "submit sub_v500.py"; do
  set -- $item
  r=$(timeout 120 okc $1 $2 --no-wait --json 2>&1)
  job=$(echo "$r" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('job_id') or d.get('id') or d.get('job') or '')" 2>/dev/null)
  echo "$1 $2 $job" | tee -a $out
  [ -z "$job" ] && echo "RAW: $r" | head -5 | tee -a $out
  sleep 8
done
