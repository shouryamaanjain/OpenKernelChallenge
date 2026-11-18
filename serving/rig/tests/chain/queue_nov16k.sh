#!/usr/bin/env bash
# Rig queue of Nov 16, eleventh version: the full validation of X13 (accepted by queue j's kernel identity tests),
# with the rung steps resized for the rig: four ranks share one 80 GB card, the pool is a fixed token count, so the
# replica rows (0.54 GB per row over the four ranks) and the full o_proj weights (2 GB) come out of the room the
# 16,384-row passes need (queue j's first rung step ran out of memory at 10.5 GB free; V9 passed at 12.6). Changes:
# prefill graphs to 640 rows and smaller pools in the rung steps, the Nov 19 flag set with 2 replica rows (the
# planned count), 8,192-row chunks where a step is not about 16K passes. Two flag sets: "Nov 18" = lending + 4
# replica rows (o_proj off), "Nov 19" = + replicated o_proj with 2 replica rows.
cd /home/ubuntu/okc-work/serving/rig
N=X13; T=/work/serving/snap-$N
BASEF="--flag swa-full-tokens-ratio=0.15 --flag hicache-size=80 --flag enable-layernorm-sp --flag cuda-graph-max-bs-prefill=2048 --flag min-free-slots-delay=12"
N18="--layernorm-sp-lend-experts --layernorm-sp-expert-replicas 4"
N19="--layernorm-sp-lend-experts --layernorm-sp-replicate-o-proj --layernorm-sp-expert-replicas 2"
st() { echo "$1 $(date -u +%T)" >> logs/chain-np.status; }
clean() { docker exec okc-serve bash -c 'cd /work/serving/rig/hid && for d in *; do case "$d" in rr2|v7cmp|sppair-tp4-e128-real-r16-a|sppair-tp4-e128-real-r16-b|sppair-tp4-e128-real-qV4-a|sppair-tp4-e128h64-p2x-a|sppair-tp4-e128-real-lnR1-b|sppair-tp4-e128-real-w216-b|sppair-tp4-e128-real-v416-b|sppair-tp4-e128-real-lrS1-a|sppair-tp4-e128-real-qV7-a|sppair-tp4-e128-real-v716-b) ;; *) rm -rf "$d";; esac; done'; }
free() { grep -m1 'GPU MiB per rank at ready' "$1" | sed 's/.*| //'; }
./ctl.sh stop > /dev/null 2>&1 || true
st "queue k started on $N $(sha256sum ../patch-$N.diff | cut -c1-16) (rung steps resized for the rig's memory)"
export RIG_LAZY=1
TAG=-rep4 KV=100000 PGM=640 FIRST4=13000 EXTRA_ENV="RIG_LOG_REPLICAS=1" tests/judge_shape_repro.sh $T $N18 > logs/shape-$N.out 2>&1
st "shape $N (Nov 18 flags: 4 replica rows; $(free logs/shape-$N.out)) done: $(grep -c 'failed=0' logs/shape-$N.out) of 2 rungs clean; fills $(grep -c 'rig: replicas filled' logs/shape-snap-$N-rep4/server.log)"
TAG=-op2 KV=95000 PGM=640 FIRST4=10000 EXTRA_ENV="RIG_LOG_REPLICAS=1 RIG_LOG_OPROJ=1" tests/judge_shape_repro.sh $T $N19 > logs/shape-${N}o.out 2>&1
st "shape $N (Nov 19 flags: o_proj + 2 replica rows; $(free logs/shape-${N}o.out)) done: $(grep -c 'failed=0' logs/shape-${N}o.out) of 2 rungs clean; fills $(grep -c 'rig: replicas filled' logs/shape-snap-$N-op2/server.log); o_proj exchanges logged $(grep -c 'rig: replicated o_proj' logs/shape-snap-$N-op2/server.log)"
tests/chain/chain_replicas.sh $T $N "--layernorm-sp-lend-experts" > logs/chain-$N-rep.out 2>&1
st "replica chain $N exit $?: $(tail -1 logs/chain-$N-rep.summary | cut -c1-90)"
clean
docker exec -e PYTHONPATH=$T/python okc-serve bash -c "cd /tmp && python /work/serving/rig/tests/experts_sequence_fuzz.py --minutes 10 --seed 3" > logs/seqfuzz-$N.out 2>&1
st "fuzz $N: $(tail -1 logs/seqfuzz-$N.out | cut -c1-110)"
NAME=$N FLAGSET="$BASEF --flag mem-fraction-static=0.78 --flag layernorm-sp-lend-experts --flag layernorm-sp-replicate-o-proj" tests/chain/chain_W3_trim.sh $T > logs/chain-$N.out 2>&1
st "chain $N (W-line chain, trimmed; replicas off, kernel steps included) exit $?: $(grep '^OVERALL' logs/chain-$N.out | cut -c1-80)"
clean
tests/chain/chain_replicas.sh $T ${N}o "--layernorm-sp-lend-experts --layernorm-sp-replicate-o-proj" > logs/chain-${N}o-rep.out 2>&1
st "replica chain $N with o_proj exit $?: $(tail -1 logs/chain-${N}o-rep.summary | cut -c1-90)"
clean
TAG=-c16op2 RUNGS=16 FIRST4=4000 TURNS=6 KV=80000 PGM=640 CHUNK=8192 EXTRA_ENV="RIG_LOG_REPLICAS=1 RIG_LOG_OPROJ=1" tests/judge_shape_repro.sh $T $N19 > logs/shape16-${N}o.out 2>&1
st "shape16 $N (Nov 19 flags, 8,192-row chunks; $(free logs/shape16-${N}o.out)) done: $(grep 'rung 16' logs/shape16-${N}o.out | cut -c1-110)"
# Nov 18 runs WITHOUT the host KV tier (T): the 16-user rung's pool is small on purpose, so prefixes are evicted
# with no host copy to reload; then the 1- and 4-user rungs the same way.
NO_HICACHE=1 TAG=-c16rep4T RUNGS=16 FIRST4=4000 TURNS=6 KV=80000 PGM=640 EXTRA_ENV="RIG_LOG_REPLICAS=1" tests/judge_shape_repro.sh $T $N18 > logs/shape16-$N.out 2>&1
st "shape16 $N (Nov 18 flags, no host tier; $(free logs/shape16-$N.out)) done: $(grep 'rung 16' logs/shape16-$N.out | cut -c1-110); tier lines in the log: $(grep -c -i 'hicache\|hierarchical' logs/shape-snap-$N-c16rep4T/server.log)"
NO_HICACHE=1 TAG=-rep4T KV=100000 PGM=640 FIRST4=13000 EXTRA_ENV="RIG_LOG_REPLICAS=1" tests/judge_shape_repro.sh $T $N18 > logs/shape-${N}T.out 2>&1
st "shape $N (Nov 18 flags, no host tier) done: $(grep -c 'failed=0' logs/shape-${N}T.out) of 2 rungs clean"
COLD=1 READY_S=2400 TAG=-cold KV=95000 PGM=640 FIRST4=10000 tests/judge_shape_repro.sh $T $N19 > logs/shape-$N-cold.out 2>&1
st "cold ladder $N (Nov 19 flags) done: $(grep -c 'failed=0' logs/shape-$N-cold.out) of 2 rungs clean"
unset RIG_LAZY
TAG=-eager CHUNK=8192 KV=60000 PGM=640 FIRST1=40000 FIRST4=6000 tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts --layernorm-sp-expert-replicas 2 > logs/shape-$N-eager.out 2>&1
st "shape $N eager loading (lending + 2 replica rows, 8,192-row chunks; $(free logs/shape-$N-eager.out)) done: $(grep -c 'failed=0' logs/shape-$N-eager.out) of 2 rungs clean"
TAG=-eagerop CHUNK=8192 KV=60000 PGM=640 FIRST1=40000 FIRST4=6000 tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts --layernorm-sp-replicate-o-proj --layernorm-sp-expert-replicas 1 > logs/shape-${N}o-eager.out 2>&1
st "shape $N eager loading (lending + o_proj + 1 replica row, 8,192-row chunks; $(free logs/shape-${N}o-eager.out)) done: $(grep -c 'failed=0' logs/shape-${N}o-eager.out) of 2 rungs clean"
clean
st "queue k done; disk: $(df -h / | tail -1 | awk '{print $4}') free"
