#!/bin/bash
# Nov 3 window triage: status + load speedups of every result present, new-candidate suggestions vs sub_v146 (auto_v144),
# and the [diag] lines of the probes.   bash scratch/runs32/triage.sh
cd /home/ubuntu/okc-work/muse_bf16_proj
D=scratch/runs31
for n in exp15b_chk exp20_chk exp21_chk exp22_s exp26_s exp23_chk exp24_chk exp25_chk pwbw_chk pgap_chk exp30_chk exp30i_s exp31_chk exp32_chk exp34_chk exp37s_s exp38s_s pring_chk exp39_chk exp40h_chk; do
  [ -f $D/$n.txt ] || { echo "== $n: (not yet)"; continue; }
  echo "== $n: $(head -1 $D/$n.txt)"
  grep -E "^(decode|verify|geomean|LOAD|load)" $D/$n.txt | head -8
  [ -f $D/$n.json ] && python3 $D/perload.py $D/$n.json 2>/dev/null | grep -E "^(decode|verify|geomean)" | head -7
  grep -E "^\[diag\]" $D/$n.txt | head -40
  MARGIN=0.15 python3 $D/auto_v144.py $D/sub_v146.py $D/$n.txt 2>/dev/null | grep -v "^== " | head -40
done
