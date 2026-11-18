#!/usr/bin/env bash
# Target-only weight-memory probe: start a dummy-weight server (no speculation), grab the
# "Load weight end" line(s), kill it.   memprobe.sh MODEL_DIR TP [extra flags...]
set -uo pipefail
M=$1; TP=$2; shift 2
LOG=/home/ubuntu/okc-work/serving/rig/logs/memprobe-$(basename $M)-tp$TP.log
docker exec -e RIG_MEMREPORT -e RIG_SHARED_GPU okc-serve bash -lc "cd /tmp && PYTHONPATH=/work/serving/rig/shim flock /work/.gpu.lock timeout 600 python -m sglang.launch_server --model-path /work/serving/rig/models/$(basename $M) --load-format dummy --tp-size $TP --ep-size $TP --quantization modelopt_fp4 --moe-runner-backend marlin --mem-fraction-static 0.85 --context-length 131072 --max-total-tokens 20000 --disable-cuda-graph --port 30100 $*" > $LOG 2>&1 &
for i in $(seq 1 120); do
  n=$(grep -c "Load weight end" $LOG 2>/dev/null); [[ ${n:-0} -ge $TP ]] && break
  grep -q -E "Traceback|Error" $LOG && break
  sleep 3
done
grep -E "Load weight end|Error" $LOG | cut -c1-300 | head -10
docker exec okc-serve bash -lc 'pkill -9 -f "port 30100"; pkill -9 -f "sglang::"; true'
wait
