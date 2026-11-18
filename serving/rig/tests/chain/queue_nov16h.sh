#!/usr/bin/env bash
# Rig queue of Nov 16, eighth version: validation of X10 (V9 + decode replicas + replica table v2 + pipelining trim),
# the Nov 18 candidate. Starts when V9's last check is logged. RIG_LAZY=1 keeps lazy kernel loading on the rig (four
# eager-loading ranks do not fit beside 16,384-row passes on one card); dumps are deleted after each step.
cd /home/ubuntu/okc-work/serving/rig
until grep -q "^final V9, lending off" logs/chain-np.status; do sleep 30; done
BASEF="--flag swa-full-tokens-ratio=0.15 --flag hicache-size=80 --flag enable-layernorm-sp --flag cuda-graph-max-bs-prefill=2048 --flag min-free-slots-delay=12"
st() { echo "$1 $(date -u +%T)" >> logs/chain-np.status; }
clean() { docker exec okc-serve bash -c 'cd /work/serving/rig/hid && for d in *; do case "$d" in rr2|v7cmp|sppair-tp4-e128-real-r16-a|sppair-tp4-e128-real-r16-b|sppair-tp4-e128-real-qV4-a|sppair-tp4-e128h64-p2x-a|sppair-tp4-e128-real-lnR1-b|sppair-tp4-e128-real-w216-b|sppair-tp4-e128-real-v416-b|sppair-tp4-e128-real-lrS1-a|sppair-tp4-e128-real-qV7-a|sppair-tp4-e128-real-v716-b) ;; *) rm -rf "$d";; esac; done'; }
export RIG_LAZY=1
tests/chain/chain_replicas.sh /work/serving/snap-X10 X10 "--layernorm-sp-lend-experts" > logs/chain-X10-rep.out 2>&1
st "replica chain X10 exit $?: $(tail -1 logs/chain-X10-rep.summary | cut -c1-90)"
clean
docker exec -e PYTHONPATH=/work/serving/snap-X10/python okc-serve bash -c "cd /tmp && python /work/serving/rig/tests/experts_sequence_fuzz.py --minutes 10 --seed 3" > logs/seqfuzz-X10.out 2>&1
st "fuzz X10: $(tail -1 logs/seqfuzz-X10.out | cut -c1-110)"
TAG=-rep4 KV=130000 FIRST4=24000 EXTRA_ENV="RIG_LOG_REPLICAS=1" tests/judge_shape_repro.sh /work/serving/snap-X10 --layernorm-sp-lend-experts --layernorm-sp-expert-replicas 4 > logs/shape-X10.out 2>&1
st "shape X10 (4 replica rows) done: $(grep -c 'failed=0' logs/shape-X10.out) of 2 rungs clean; fills $(grep -c 'rig: replicas filled' logs/shape-snap-X10-rep4/server.log)"
TAG=-c16rep4 RUNGS=16 FIRST4=4000 TURNS=6 KV=100000 PGM=640 EXTRA_ENV="RIG_LOG_REPLICAS=1" tests/judge_shape_repro.sh /work/serving/snap-X10 --layernorm-sp-lend-experts --layernorm-sp-expert-replicas 4 > logs/shape16-X10.out 2>&1
st "shape16 X10 done: $(grep 'rung 16' logs/shape16-X10.out | cut -c1-110)"
NAME=X10 FLAGSET="$BASEF --flag mem-fraction-static=0.73 --flag layernorm-sp-lend-experts" tests/chain/chain_V5_trim.sh /work/serving/snap-X10 > logs/chain-X10.out 2>&1
st "chain X10 (replicas off, kernel steps included) exit $?: $(grep '^OVERALL' logs/chain-X10.out | cut -c1-80)"
clean
st "queue h done; disk: $(df -h / | tail -1 | awk '{print $4}') free"
