#!/usr/bin/env bash
# run_sp_pair.sh TAG TP   -> same model without and with --enable-layernorm-sp, hidden states compared.
# Env: CHUNK (8192) PGM (512: prefill graph buckets up to this many tokens) LENGTHS NEW TREE
#      COMMON_FLAGS (extra server flags for both launches, e.g. "--cuda-graph-bs-prefill 320 4608")
TAG=$1; TP=$2
cd /home/ubuntu/okc-work/serving/rig
for mode in base sp; do
  flags="${COMMON_FLAGS:-}"; [[ $mode == sp ]] && flags="$flags --enable-layernorm-sp"
  docker exec okc-serve rm -rf /work/serving/rig/hid/$TAG-$mode
  EXTRA_ENV="RIG_DUMP_HIDDEN=/work/serving/rig/hid/$TAG-$mode ${EXTRA_ENV_MORE:-}" tests/run_sp.sh $TAG-$mode $TP "$flags" || { echo "RUN FAILED: $TAG-$mode"; exit 1; }
done
docker exec okc-serve python3 /work/serving/rig/tests/hidden_diff.py /work/serving/rig/hid/$TAG-base /work/serving/rig/hid/$TAG-sp --shards $TP
docker exec okc-serve python3 /work/serving/rig/tests/sp_compare.py diff /work/serving/rig/logs/sp-$TAG-base.json /work/serving/rig/logs/sp-$TAG-sp.json
grep -c "saved /work" logs/sp-$TAG-base.log logs/sp-$TAG-sp.log
