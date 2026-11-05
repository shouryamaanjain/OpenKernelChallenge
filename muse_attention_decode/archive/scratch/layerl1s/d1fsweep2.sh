#!/bin/bash
cd /home/ubuntu/okc-work/muse_attention_decode/scratch/layerl1s
SH="1:full:1:80000,1:full:1:20000,1:full:1:120000"
for rnd in 1 2; do
for P in none '{"nc":8,"coop":0,"n_splits":252}' '{"nc":8,"coop":1,"n_splits":264}' '{"nc":8,"coop":1,"n_splits":176}'; do
  echo "== plan $P (round $rnd)"
  if [ "$P" = "none" ]; then
    docker exec -e REPS=30 okc bash -lc "cd /work/muse_decode_layer && timeout 900 python3 dev/nearby.py /work/muse_attention_decode/scratch/layerl1s/f62c_d1fp_t.py '$SH'" 2>&1 | grep -E "bs |Error|error:|Traceback" | head -4
  else
    docker exec -e REPS=30 -e "ATST_D1FPLAN=$P" okc bash -lc "cd /work/muse_decode_layer && timeout 900 python3 dev/nearby.py /work/muse_attention_decode/scratch/layerl1s/f62c_d1fp_t.py '$SH'" 2>&1 | grep -E "bs |Error|error:|Traceback" | head -4
  fi
done; done
echo SWEEPDONE
