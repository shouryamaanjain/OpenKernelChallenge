#!/bin/bash
# scored-run variants of sub_v592.py (H200-neutral knob combinations; distinct module tags)
cd /home/ubuntu/okc-work/muse_attention_decode
i=0
while read d1f hs qpd f1; do
  i=$((i+1)); t=$(printf "r%02d" $i)
  python3 scratch/setflags.py sub_v592.py scratch/r1104/sub_v6$t.py D1F_DT=$d1f HS_DT=$hs Q_QPD=$qpd G3_F1=$f1 tag=v6$t > /dev/null
  echo "$t D1F_DT=$d1f HS_DT=$hs Q_QPD=$qpd G3_F1=$f1 $(wc -c < scratch/r1104/sub_v6$t.py)"
done <<'LIST'
False True 5 False
True True 5 False
True False 5 False
False False 5 False
False True 6 False
True True 6 False
False True 5 True
True True 5 True
False True 7 False
True False 6 False
False False 6 False
True False 5 True
False False 5 True
False True 6 True
LIST
