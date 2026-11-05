#!/bin/bash
# usage (host): validate.sh /home/ubuntu/okc-work/muse_decode_layer/sub_X.py TAG [seed_list]
# renamed-module cold copy -> 74 nearby shapes -> held-out seeds; results in scratch/val62/<TAG>_*.log
SRC=$1; TAG=$2; SEEDS=${3:-133,134,135,136,137,138,139,140,141,142,143,144}
D=/home/ubuntu/okc-work/muse_bf16_proj/scratch/val62
python3 - "$SRC" "$D/$TAG.py" "$TAG" <<'PY'
import sys
s = open(sys.argv[1]).read(); t = sys.argv[3]
s = s.replace('f"muse_layer_', 'f"' + t + '_muse_layer_').replace('"muse_layer_', '"' + t + '_muse_layer_')
s = s.replace('f"' + t + '_' + t + '_muse_layer_', 'f"' + t + '_muse_layer_')
compile(s, sys.argv[2], "exec"); open(sys.argv[2], "w").write(s); print("copy", sys.argv[2], len(s.encode()))
PY
rm -f $D/${TAG}_done.flag
docker exec -d okc bash -lc "cd /work/muse_decode_layer && S=\$(cat /work/muse_bf16_proj/scratch/val62/shapes.txt) && REPS=10 MUSE_LT_SEARCH=0 timeout 3600 python3 dev/nearby.py /work/muse_bf16_proj/scratch/val62/$TAG.py \"\$S\" > /work/muse_bf16_proj/scratch/val62/${TAG}_near.log 2>&1; MUSE_LT_SEARCH=0 flock /work/.gpu.lock timeout 3600 python3 dev/seed_robust.py /work/muse_bf16_proj/scratch/val62/$TAG.py $SEEDS > /work/muse_bf16_proj/scratch/val62/${TAG}_seeds.log 2>&1; echo done > /work/muse_bf16_proj/scratch/val62/${TAG}_done.flag"
echo started $TAG
