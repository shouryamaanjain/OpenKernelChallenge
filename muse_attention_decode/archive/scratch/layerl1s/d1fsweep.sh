#!/bin/bash
cd /home/ubuntu/okc-work/muse_attention_decode/scratch/layerl1s
SH="1:full:1:80000"
for P in none '{"nc":8,"coop":0,"n_splits":252}' '{"nc":8,"coop":1,"n_splits":264}' '{"nc":8,"coop":1,"n_splits":198}' '{"nc":8,"coop":1,"n_splits":176}' '{"nc":8,"coop":1,"n_splits":132}' '{"nc":4,"coop":1,"n_splits":252}' '{"nc":16,"coop":1,"n_splits":252}' '{"cs":4,"n_splits":252}' '{"cs":8,"n_splits":256}' '{"nc":8,"coop":1,"n_splits":252,"w0":1135}' none; do
  echo "== plan $P"
  if [ "$P" = "none" ]; then
    docker exec -e REPS=30 okc bash -lc "cd /work/muse_decode_layer && timeout 900 python3 dev/nearby.py /work/muse_attention_decode/scratch/layerl1s/f62c_d1fp_t.py '$SH'" 2>&1 | grep -E "bs |Error|error:|Traceback" | head -3
  else
    docker exec -e REPS=30 -e "ATST_D1FPLAN=$P" okc bash -lc "cd /work/muse_decode_layer && timeout 900 python3 dev/nearby.py /work/muse_attention_decode/scratch/layerl1s/f62c_d1fp_t.py '$SH'" 2>&1 | grep -E "bs |Error|error:|Traceback" | head -3
  fi
done
echo SWEEPDONE
