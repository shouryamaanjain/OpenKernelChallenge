#!/bin/bash
# Digest of tonight's H200 check logs (profiles/<file>.<job>.log, job ids from scratch/h200_jobs.txt): A/B estimates + probe lines
cd /home/ubuntu/okc-work/muse_attention_decode
jobof() { grep " $1.py " scratch/h200_jobs.txt | tail -1 | grep -o '"job[_id]*" *: *"[0-9a-f]*"' | grep -o '[0-9a-f]\{12,\}' | tail -1; }
for f in sub_ab106 sub_ab107 sub_ab108 sub_ab98 sub_ab99 sub_ab100 sub_ab97 sub_ab109; do
  job=$(jobof $f); log=profiles/$f.$job.log
  [ -z "$job" ] && continue
  [ -f "$log" ] || { echo "== $f $job: (no log yet)"; continue; }
  echo "== $f ($log)"; grep -m1 "^AB " $log; python3 scratch/ab_score.py $log | head -24
done
for f in sub_probe34 sub_probe35 sub_probe36 sub_probe37 sub_probe31 sub_probe32 sub_probe33 sub_probe29 sub_probe30; do
  job=$(jobof $f); log=profiles/$f.$job.log
  [ -z "$job" ] && continue
  [ -f "$log" ] || { echo "== $f $job: (no log yet)"; continue; }
  echo "== $f ($log)"; grep -E "^(PR|P3|GAP|GAP37|SL|PB|PC)[0-9]*|^P[0-9]+ " $log | grep -v "final CTA stamps" | head -40
done
