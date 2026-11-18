#!/usr/bin/env bash
# Decode expert replicas on real-like expert weights (model -e128-real(s) through the real loader), 4 ranks, same
# tree for both sides, 8,192-row chunks eager, lending on in both (replicas fill from the first lending pass):
#   a   TREE, --layernorm-sp-lend-experts (reference)
#   b   + --layernorm-sp-expert-replicas R: prefill hidden states must be bit-identical (replicas only touch calls
#       of at most 32 tokens); the verify steps' final hidden states (shim RIG_DUMP_VERIFY; the dummy model's
#       log-probabilities are near uniform and show nothing) must agree within rounding
#   c   b with rank 1's replica rows left empty (shim RIG_REPLICA_BREAK=rows): must be far off
#   d   b with rank 1 keeping an empty table (RIG_REPLICA_BREAK=table): must be far off
#   e   (model -e128-reals) b with replicas on another expert's scale (RIG_REPLICA_BREAK_SCALE): must be far off
# Prompts: one long prompt first (its first chunk fills the tables), then single prompts (8-token verify steps) and
# batches of 2-4 prompts (16-32 token steps).
#   replica_real_pair.sh TREE [R] [MODEL_SUFFIX]      env FLAGS_BOTH: flags of both sides (default: lending only),
#   ONLY=b: skip the controls
cd /home/ubuntu/okc-work/serving/rig
T=${1:-/work/serving/wt-m}; R=${2:-2}; M=${3:--e128-real}; L=${LENGTHS:-9000,1300,2x900,4x800,3x700,2000}
NEW=${NEW:-48}; N=$(basename $T)$R
run() {  # tag, env for b, reuse
  (
    export RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 EXTRA_ENV_MORE="RIG_LOG_REPLICAS=1 $2" TAG=$1 PGM=2048
    export EXTRA_ENV_BOTH="RIG_DUMP_VERIFY=6144"
    export FLAGS_MORE="${FLAGS_BOTH:---layernorm-sp-lend-experts}" FLAGS_MORE_B="--layernorm-sp-expert-replicas $R"
    [[ -n ${3:-} ]] && export REUSE_A=$3
    tests/run_sp_tree_pair.sh 4 $M $T $T $L $NEW 2>&1 | grep -v "prompt=\|^batch \|rms_norm\|UserWarning" | tail -60 | cut -c1-230
  )
  docker exec okc-serve python3 /work/serving/rig/tests/verify_ring_diff.py /work/serving/rig/hid/sppair-tp4$M${3:-$1}-a \
    /work/serving/rig/hid/sppair-tp4$M$1-b
  grep -h "rig: replicas filled" logs/sppair-tp4$M$1/server-b.log | sed 's/.*rig: replicas/replicas/' | sort | uniq -c | head -12
}
echo "=== a/b: $T, replicas off vs $R rows ($M) $(date -u +%T)"
run -rp$N ""
[[ ${ONLY:-} == b ]] && { echo "REPLICA REAL PAIR $N done (no controls) $(date -u +%T)"; exit 0; }
echo "=== c: NEGATIVE CONTROL (rank 1's replica rows empty) $(date -u +%T)"
run -rc$N "RIG_REPLICA_BREAK=rows" -rp$N
echo "=== d: NEGATIVE CONTROL (rank 1 keeps an empty table) $(date -u +%T)"
run -rd$N "RIG_REPLICA_BREAK=table" -rp$N
if [[ $M == *reals ]]; then
  echo "=== e: NEGATIVE CONTROL (replicas on another expert's scale) $(date -u +%T)"
  run -re$N "RIG_REPLICA_BREAK_SCALE=1" -rp$N
fi
echo "REPLICA REAL PAIR $N done $(date -u +%T)"
