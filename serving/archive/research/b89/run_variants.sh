#!/bin/bash
# Run overlap_decode_bench.py variants under ONE hold of the GPU lock, with a GPU clock/power log per variant.
#   flock /home/ubuntu/okc-work/.gpu.lock bash run_variants.sh "tag1 args..." "tag2 args..."
R=/home/ubuntu/okc-work/serving/research/b89
for spec in "$@"; do
  set -- $spec
  tag=$1; shift
  echo "=== $tag: $*  ($(date -u +%T))"
  nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_throttle_reasons.active \
    --format=csv,noheader -lms 250 > $R/$tag.clocks.csv &
  logger=$!
  docker exec okc-serve timeout -s KILL 400 env PYTHONPATH=/work/serving/snap-PL9p/python \
    python /work/serving/rig/bench/overlap_decode_bench.py --watchdog 30 --json /work/serving/research/b89/$tag.json "$@" \
    2>&1 | grep -v Warning > $R/$tag.log
  echo "exit ${PIPESTATUS[0]}"
  kill $logger
  grep -E "PREFILL solo|DECODE|period|baselines|WATCHDOG|rror|max memory" $R/$tag.log | cut -c1-700
done
