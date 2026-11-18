#!/usr/bin/env bash
# Queue 18 (after pl17): rerun of pl16-1 on snap-PL10a. Its side b did not start: the shim's check hook named the
# all-to-all function that PL8b removed (fixed in the shim at 23:50). Whole passes pulled, dummy, 8,192-row chunks on
# both sides, side a without the pull flag, RIG_RS_SUM=1 on both: bit-identical expected.
cd /home/ubuntu/okc-work/serving/rig
T=/work/serving/snap-PL10a; D=/work/serving/rig/hid
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl17 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
PGM=640 MAX_TOTAL_TOKENS=70000 TOL=1e9 TAG=-q1b CHUNK=8192 EXTRA_ENV_BOTH="RIG_RS_SUM=1" EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PIPELINE_CHECK=1 RIG_PIPELINE_CHECK_SUM=1" FLAGS_MORE="--max-prefill-tokens 8192" \
  FLAGS_MORE_B="--layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $T $T 16500,2x16500,6000,3x3000 24 > logs/q1b.out 2>&1
N=sppair-tp4-e128h64-q1b
st "pl18-1 PL10a whole passes pulled (no pass cut), dummy (bit-identical expected): $(docker exec okc-serve python3 /work/serving/rig/tests/cmp_prefix.py $D/$N-a $D/$N-b 2>&1 | tr '\n' ';' | cut -c1-420) | $(grep -h 'rig: pipeline sum check\|rig: RIG_RS_SUM\|exchanges over CUDA IPC outside\|SP pipeline' logs/$N/server-b.log | sed 's/.*rig: //; s/.*\] SP pipeline/SP pipeline/' | sort | uniq -c | sort -rn | head -5 | tr '\n' ';' | cut -c1-560) | greedy $(grep 'greedy prefix' logs/q1b.out | sed 's/.*greedy prefix: //' | cut -c1-6 | tr '\n' ' ')| exceptions b $(grep -c 'Scheduler hit an exception' logs/$N/server-b.log), gathers differing $(grep -c DIFFERS logs/$N/server-b.log)"
# pl16-6 again with a pool the card can hold: on the rig four ranks share 80 GB, and replica rows (4 per layer) plus the
# doubled outboxes leave too little for a 16,384-row pass with lending (1.25 GiB asked with 0.99 GiB free). The judge
# has ~33 GB free per GPU after its pool. Same flags, KV 95,000 -> 70,000 tokens, and a second run with 2 replica rows.
for R in 4 2; do
  TAG=-q6r$R KV=70000 PGM=640 FIRST4=10000 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_REPLICAS=1" tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts --layernorm-sp-expert-replicas $R \
    --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull > logs/shape-PL10a-q6r$R.out 2>&1
  st "pl18-2 PL10a judge shape, smaller pool (lending + $R replica rows + pull; two parts, other SP passes pulled whole): $(grep -c 'failed=0' logs/shape-PL10a-q6r$R.out) of 2 rungs clean; $(grep -m1 'GPU MiB per rank at ready' logs/shape-PL10a-q6r$R.out | sed 's/.*| //'); exceptions $(grep -c 'Scheduler hit an exception' logs/shape-snap-PL10a-q6r$R/server.log); OOM $(grep -c OutOfMemory logs/shape-snap-PL10a-q6r$R/server.log); fills $(grep -c 'rig: replicas filled' logs/shape-snap-PL10a-q6r$R/server.log); $(grep -h 'rig: pipelined pass\|outside pipelined' logs/shape-snap-PL10a-q6r$R/server.log | sed 's/.*rig: //' | sort | uniq -c | sort -rn | head -3 | tr '\n' ';' | cut -c1-260) $(grep 'rung' logs/shape-PL10a-q6r$R.out | cut -c1-100 | tr '\n' ';')"
done
./ctl.sh stop > /dev/null 2>&1
st "queue pl18 done"
