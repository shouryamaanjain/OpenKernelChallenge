#!/bin/bash
# A7 d32s plan sweep in-layer (renamed final62c copy, tuned entry injected via ATST_A7PLAN); JSON without spaces, quoted env
cd /home/ubuntu/okc-work/muse_attention_decode/scratch/layerl1s
SH="32:sliding:1:80000,32:sliding:1:20000"
for rnd in 1 2; do
for P in none '{"coop":1}' '{"n_splits":6}' '{"n_splits":10}' '{"n_splits":12}' '{"cs":8,"ncl":1}' '{"cs":4,"ncl":2}'; do
  echo "== plan $P (round $rnd)"
  if [ "$P" = "none" ]; then
    docker exec -e REPS=30 okc bash -lc "cd /work/muse_decode_layer && timeout 1200 python3 dev/nearby.py /work/muse_attention_decode/scratch/layerl1s/f62c_a7p_t.py '$SH'" 2>&1 | grep -E "bs |Error|error:|Traceback" | head -4
  else
    docker exec -e REPS=30 -e "ATST_A7PLAN=$P" okc bash -lc "cd /work/muse_decode_layer && timeout 1200 python3 dev/nearby.py /work/muse_attention_decode/scratch/layerl1s/f62c_a7p_t.py '$SH'" 2>&1 | grep -E "bs |Error|error:|Traceback" | head -4
  fi
done; done
echo SWEEPDONE
