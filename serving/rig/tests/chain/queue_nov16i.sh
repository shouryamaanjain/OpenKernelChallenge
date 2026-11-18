#!/usr/bin/env bash
# Rig queue of Nov 16, ninth version: validation of X12 = X10 + replicated o_proj - rebalancer wiring + hygiene + the
# planner's general batch sizes (patch-X12.diff, snap-X12). Replaces queue_nov16h.sh (X10). Starts when V9's last
# check is logged. Two flag sets: "Nov 18" = lending + 4 replica rows (o_proj off), "Nov 19" = + replicated o_proj
# with 3 replica rows. RIG_LAZY=1 keeps lazy kernel loading in the memory-tight steps (four eager-loading ranks do
# not fit beside 16,384-row passes on one card); the eager mode gets its own rungs at 8,192-row chunks at the end.
cd /home/ubuntu/okc-work/serving/rig
until grep -q "^final V9, lending off" logs/chain-np.status; do sleep 30; done
T=/work/serving/snap-X12
BASEF="--flag swa-full-tokens-ratio=0.15 --flag hicache-size=80 --flag enable-layernorm-sp --flag cuda-graph-max-bs-prefill=2048 --flag min-free-slots-delay=12"
N18="--layernorm-sp-lend-experts --layernorm-sp-expert-replicas 4"
N19="--layernorm-sp-lend-experts --layernorm-sp-replicate-o-proj --layernorm-sp-expert-replicas 3"
st() { echo "$1 $(date -u +%T)" >> logs/chain-np.status; }
clean() { docker exec okc-serve bash -c 'cd /work/serving/rig/hid && for d in *; do case "$d" in rr2|v7cmp|sppair-tp4-e128-real-r16-a|sppair-tp4-e128-real-r16-b|sppair-tp4-e128-real-qV4-a|sppair-tp4-e128h64-p2x-a|sppair-tp4-e128-real-lnR1-b|sppair-tp4-e128-real-w216-b|sppair-tp4-e128-real-v416-b|sppair-tp4-e128-real-lrS1-a|sppair-tp4-e128-real-qV7-a|sppair-tp4-e128-real-v716-b) ;; *) rm -rf "$d";; esac; done'; }
st "queue i (X12 $(sha256sum ../patch-X12.diff | cut -c1-16)) started; shim anchors: $(python3 tests/shim_compat.py /home/ubuntu/okc-work/serving/snap-X12 2>/dev/null | tail -1)"
export RIG_LAZY=1
TAG=-rep4 KV=130000 FIRST4=24000 EXTRA_ENV="RIG_LOG_REPLICAS=1" tests/judge_shape_repro.sh $T $N18 > logs/shape-X12.out 2>&1
st "shape X12 (Nov 18 flags: 4 replica rows) done: $(grep -c 'failed=0' logs/shape-X12.out) of 2 rungs clean; fills $(grep -c 'rig: replicas filled' logs/shape-snap-X12-rep4/server.log)"
TAG=-op3 KV=130000 FIRST4=24000 EXTRA_ENV="RIG_LOG_REPLICAS=1 RIG_LOG_OPROJ=1" tests/judge_shape_repro.sh $T $N19 > logs/shape-X12o.out 2>&1
st "shape X12 (Nov 19 flags: o_proj + 3 replica rows) done: $(grep -c 'failed=0' logs/shape-X12o.out) of 2 rungs clean; fills $(grep -c 'rig: replicas filled' logs/shape-snap-X12-op3/server.log); o_proj exchanges logged $(grep -c 'rig: replicated o_proj' logs/shape-snap-X12-op3/server.log)"
tests/chain/chain_replicas.sh $T X12 "--layernorm-sp-lend-experts" > logs/chain-X12-rep.out 2>&1
st "replica chain X12 exit $?: $(tail -1 logs/chain-X12-rep.summary | cut -c1-90)"
clean
docker exec -e PYTHONPATH=$T/python okc-serve bash -c "cd /tmp && python /work/serving/rig/tests/experts_sequence_fuzz.py --minutes 10 --seed 3" > logs/seqfuzz-X12.out 2>&1
st "fuzz X12: $(tail -1 logs/seqfuzz-X12.out | cut -c1-110)"
NAME=X12 FLAGSET="$BASEF --flag mem-fraction-static=0.78 --flag layernorm-sp-lend-experts --flag layernorm-sp-replicate-o-proj" tests/chain/chain_W3_trim.sh $T > logs/chain-X12.out 2>&1
st "chain X12 (W-line chain, trimmed; replicas off, kernel steps included) exit $?: $(grep '^OVERALL' logs/chain-X12.out | cut -c1-80)"
clean
tests/chain/chain_replicas.sh $T X12o "--layernorm-sp-lend-experts --layernorm-sp-replicate-o-proj" > logs/chain-X12o-rep.out 2>&1
st "replica chain X12 with o_proj exit $?: $(tail -1 logs/chain-X12o-rep.summary | cut -c1-90)"
clean
TAG=-c16op3 RUNGS=16 FIRST4=4000 TURNS=6 KV=100000 PGM=640 EXTRA_ENV="RIG_LOG_REPLICAS=1 RIG_LOG_OPROJ=1" tests/judge_shape_repro.sh $T $N19 > logs/shape16-X12o.out 2>&1
st "shape16 X12 (Nov 19 flags) done: $(grep 'rung 16' logs/shape16-X12o.out | cut -c1-110)"
# Nov 18 runs WITHOUT the host KV tier (T): the 16-user rung's pool is small on purpose, so prefixes are evicted
# with no host copy to reload; then the 1- and 4-user rungs the same way.
NO_HICACHE=1 TAG=-c16rep4T RUNGS=16 FIRST4=4000 TURNS=6 KV=100000 PGM=640 EXTRA_ENV="RIG_LOG_REPLICAS=1" tests/judge_shape_repro.sh $T $N18 > logs/shape16-X12.out 2>&1
st "shape16 X12 (Nov 18 flags, no host tier) done: $(grep 'rung 16' logs/shape16-X12.out | cut -c1-110); tier lines in the log: $(grep -c -i 'hicache\|hierarchical' logs/shape-snap-X12-c16rep4T/server.log)"
NO_HICACHE=1 TAG=-rep4T KV=130000 FIRST4=24000 EXTRA_ENV="RIG_LOG_REPLICAS=1" tests/judge_shape_repro.sh $T $N18 > logs/shape-X12T.out 2>&1
st "shape X12 (Nov 18 flags, no host tier) done: $(grep -c 'failed=0' logs/shape-X12T.out) of 2 rungs clean"
COLD=1 TAG=-cold KV=130000 FIRST4=24000 tests/judge_shape_repro.sh $T $N19 > logs/shape-X12-cold.out 2>&1
st "cold ladder X12 (Nov 19 flags) done: $(grep -c 'failed=0' logs/shape-X12-cold.out) of 2 rungs clean"
unset RIG_LAZY
TAG=-eager CHUNK=8192 KV=70000 PGM=640 FIRST1=40000 FIRST4=10000 tests/judge_shape_repro.sh $T $N18 > logs/shape-X12-eager.out 2>&1
st "shape X12 eager loading (Nov 18 flags, 8,192-row chunks) done: $(grep -c 'failed=0' logs/shape-X12-eager.out) of 2 rungs clean"
TAG=-eagerop CHUNK=8192 KV=70000 PGM=640 FIRST1=40000 FIRST4=10000 tests/judge_shape_repro.sh $T $N19 > logs/shape-X12o-eager.out 2>&1
st "shape X12 eager loading (Nov 19 flags, 8,192-row chunks) done: $(grep -c 'failed=0' logs/shape-X12o-eager.out) of 2 rungs clean"
clean
st "queue i done; disk: $(df -h / | tail -1 | awk '{print $4}') free"
