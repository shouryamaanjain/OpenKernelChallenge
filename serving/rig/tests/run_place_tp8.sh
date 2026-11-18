#!/usr/bin/env bash
# The shipped placement file on 8 ranks with 256 experts (5-layer dummy model through the real loader):
# weights must land in placement order on all ranks; the first tap may differ from the trivial launch only by
# bf16 summation rounding (the dummy model amplifies it in later layers).   run_place_tp8.sh TREE PLACEMENT_JSON
set -uo pipefail
TREE=$1; JSON=$(realpath "$2")
RIG=/home/ubuntu/okc-work/serving/rig
cd $RIG
if [[ ! -f models/muse-L5-none-real/model.safetensors.index.json ]]; then
  ./ctl.sh stop > /dev/null 2>&1
  MODEL_SUFFIX=-none CHUNKED_PREFILL=16384 LOG=/work/serving/rig/logs/dump-none.log \
    EXTRA_ENV="RIG_DUMP_STATE=/work/serving/rig/models/muse-L5-none-real RIG_DUMP_SRC=/work/serving/rig/models/muse-L5-none" \
    timeout 1200 ./launch.sh 1 5 $TREE > /tmp/dump-none.out 2>&1
  grep "RIG_DUMP_STATE: wrote" logs/dump-none.log | cut -c1-160
  docker exec okc-serve python3 /work/serving/rig/real_ckpt_fix.py /work/serving/rig/models/muse-L5-none-real 2>&1 | tail -1
  ./ctl.sh stop > /dev/null 2>&1
fi
KINDS="none file" PLACEMENT_FILE=$JSON MAX_TOTAL_TOKENS=30000 CHUNKED_PREFILL=2048 LAUNCH_FLAGS="--cuda-graph-max-bs-decode 8" \
  ./tests/run_place_pair.sh 8 $TREE -none-real 256 300,1800 2>&1 | tail -22
docker exec -i okc-serve python3 - <<'PY' 2>&1 | grep -v Warning | tail -8
import torch
for f in ("aux-0.pt", "aux-1.pt"):
    a = torch.load(f"/work/serving/rig/hid/place-tp8-none-real-none/{f}").float()
    b = torch.load(f"/work/serving/rig/hid/place-tp8-none-real-file/{f}").float()
    w = a.shape[1] // 5
    print(f, "rel L2 per tap:", " ".join(f"{float((a[:, t*w:(t+1)*w] - b[:, t*w:(t+1)*w]).norm() / a[:, t*w:(t+1)*w].norm()):.2e}" for t in range(5)))
PY
