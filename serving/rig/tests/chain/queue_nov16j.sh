#!/usr/bin/env bash
# Rig queue of Nov 16, tenth version: X13 = X12 + the dead CUDA code removed (research/b74/dead items a-f), accepted
# only if its kernels are BIT-IDENTICAL to X12's; then the full validation of queue_nov16i.sh on the accepted tree
# (X13, or X12 if an identity test fails). Starts when V9's last check is logged. Two flag sets: "Nov 18" = lending
# + 4 replica rows (o_proj off), "Nov 19" = + replicated o_proj with 3 replica rows. RIG_LAZY=1 keeps lazy kernel
# loading in the memory-tight steps; the eager mode gets its own rungs at 8,192-row chunks at the end.
cd /home/ubuntu/okc-work/serving/rig
until grep -q "^final V9, lending off" logs/chain-np.status; do sleep 30; done
A=/work/serving/snap-X12; Z=/work/serving/snap-X13
BASEF="--flag swa-full-tokens-ratio=0.15 --flag hicache-size=80 --flag enable-layernorm-sp --flag cuda-graph-max-bs-prefill=2048 --flag min-free-slots-delay=12"
N18="--layernorm-sp-lend-experts --layernorm-sp-expert-replicas 4"
N19="--layernorm-sp-lend-experts --layernorm-sp-replicate-o-proj --layernorm-sp-expert-replicas 3"
st() { echo "$1 $(date -u +%T)" >> logs/chain-np.status; }
clean() { docker exec okc-serve bash -c 'cd /work/serving/rig/hid && for d in *; do case "$d" in rr2|v7cmp|sppair-tp4-e128-real-r16-a|sppair-tp4-e128-real-r16-b|sppair-tp4-e128-real-qV4-a|sppair-tp4-e128h64-p2x-a|sppair-tp4-e128-real-lnR1-b|sppair-tp4-e128-real-w216-b|sppair-tp4-e128-real-v416-b|sppair-tp4-e128-real-lrS1-a|sppair-tp4-e128-real-qV7-a|sppair-tp4-e128-real-v716-b) ;; *) rm -rf "$d";; esac; done'; }
py() { local tree=$1; shift; docker exec -e PYTHONPATH=$tree/python okc-serve bash -c "cd /tmp && python $*"; }
./ctl.sh stop > /dev/null 2>&1 || true
st "queue j started: X12 $(sha256sum ../patch-X12.diff | cut -c1-16), X13 $(sha256sum ../patch-X13.diff | cut -c1-16); shim anchors X13: $(python3 tests/shim_compat.py /home/ubuntu/okc-work/serving/snap-X13 2>/dev/null | tail -1)"
# --- X13's kernels against X12's, bit for bit
D=/work/serving/rig/hid/x13id; docker exec okc-serve rm -rf $D; docker exec okc-serve mkdir -p $D
py $A /work/serving/rig/tests/experts_tree_compare.py dump $D > logs/x13id-experts-dump.out 2>&1
py $Z /work/serving/rig/tests/experts_tree_compare.py check $D > logs/x13id-experts-check.out 2>&1
id1=$(grep -c "^RESULT: [0-9]* cases, 0 failed, largest row error 0.0e+00" logs/x13id-experts-check.out)
py $A /work/serving/rig/tests/experts_sequence_fuzz.py --calls 20000 --seed 5 --hash-out $D/fuzz.txt > logs/x13id-fuzz-dump.out 2>&1
py $Z /work/serving/rig/tests/experts_sequence_fuzz.py --calls 20000 --seed 5 --hash-check $D/fuzz.txt > logs/x13id-fuzz-check.out 2>&1
id2=$(grep -c "^RESULT: 20000 calls.*20000 outputs bit-identical to the other tree" logs/x13id-fuzz-check.out)
py $A /work/serving/rig/tests/test_verify_attention.py --dump $D > logs/x13id-attn-dump.out 2>&1
py $Z /work/serving/rig/tests/test_verify_attention.py --check $D > logs/x13id-attn-check.out 2>&1
id3=$(grep -c "^RESULT: PASS" logs/x13id-attn-check.out)
py $Z /work/serving/rig/tests/experts_replica_check.py --cases 48 > logs/x13id-replica.out 2>&1
id4=$(grep -c "^RESULT: 96 steps, 0 failed" logs/x13id-replica.out)
docker exec okc-serve rm -rf $D
st "X13 kernels vs X12: expert cases identical $id1 ($(grep '^RESULT' logs/x13id-experts-check.out | cut -c1-70)); fuzz $id2 ($(tail -1 logs/x13id-fuzz-check.out | cut -c1-90)); attention $id3 ($(grep '^TREE COMPARE' logs/x13id-attn-check.out | cut -c1-90)); replica check $id4"
if [[ $id1 == 1 && $id2 == 1 && $id3 == 1 && $id4 == 1 ]]; then N=X13; else N=X12; fi
T=/work/serving/snap-$N
st "validating $N (X13 only if all four identity tests passed)"
export RIG_LAZY=1
TAG=-rep4 KV=130000 FIRST4=24000 EXTRA_ENV="RIG_LOG_REPLICAS=1" tests/judge_shape_repro.sh $T $N18 > logs/shape-$N.out 2>&1
st "shape $N (Nov 18 flags: 4 replica rows) done: $(grep -c 'failed=0' logs/shape-$N.out) of 2 rungs clean; fills $(grep -c 'rig: replicas filled' logs/shape-snap-$N-rep4/server.log)"
TAG=-op3 KV=130000 FIRST4=24000 EXTRA_ENV="RIG_LOG_REPLICAS=1 RIG_LOG_OPROJ=1" tests/judge_shape_repro.sh $T $N19 > logs/shape-${N}o.out 2>&1
st "shape $N (Nov 19 flags: o_proj + 3 replica rows) done: $(grep -c 'failed=0' logs/shape-${N}o.out) of 2 rungs clean; fills $(grep -c 'rig: replicas filled' logs/shape-snap-$N-op3/server.log); o_proj exchanges logged $(grep -c 'rig: replicated o_proj' logs/shape-snap-$N-op3/server.log)"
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
TAG=-c16op3 RUNGS=16 FIRST4=4000 TURNS=6 KV=100000 PGM=640 EXTRA_ENV="RIG_LOG_REPLICAS=1 RIG_LOG_OPROJ=1" tests/judge_shape_repro.sh $T $N19 > logs/shape16-${N}o.out 2>&1
st "shape16 $N (Nov 19 flags) done: $(grep 'rung 16' logs/shape16-${N}o.out | cut -c1-110)"
# Nov 18 runs WITHOUT the host KV tier (T): the 16-user rung's pool is small on purpose, so prefixes are evicted
# with no host copy to reload; then the 1- and 4-user rungs the same way.
NO_HICACHE=1 TAG=-c16rep4T RUNGS=16 FIRST4=4000 TURNS=6 KV=100000 PGM=640 EXTRA_ENV="RIG_LOG_REPLICAS=1" tests/judge_shape_repro.sh $T $N18 > logs/shape16-$N.out 2>&1
st "shape16 $N (Nov 18 flags, no host tier) done: $(grep 'rung 16' logs/shape16-$N.out | cut -c1-110); tier lines in the log: $(grep -c -i 'hicache\|hierarchical' logs/shape-snap-$N-c16rep4T/server.log)"
NO_HICACHE=1 TAG=-rep4T KV=130000 FIRST4=24000 EXTRA_ENV="RIG_LOG_REPLICAS=1" tests/judge_shape_repro.sh $T $N18 > logs/shape-${N}T.out 2>&1
st "shape $N (Nov 18 flags, no host tier) done: $(grep -c 'failed=0' logs/shape-${N}T.out) of 2 rungs clean"
COLD=1 TAG=-cold KV=130000 FIRST4=24000 tests/judge_shape_repro.sh $T $N19 > logs/shape-$N-cold.out 2>&1
st "cold ladder $N (Nov 19 flags) done: $(grep -c 'failed=0' logs/shape-$N-cold.out) of 2 rungs clean"
unset RIG_LAZY
TAG=-eager CHUNK=8192 KV=70000 PGM=640 FIRST1=40000 FIRST4=10000 tests/judge_shape_repro.sh $T $N18 > logs/shape-$N-eager.out 2>&1
st "shape $N eager loading (Nov 18 flags, 8,192-row chunks) done: $(grep -c 'failed=0' logs/shape-$N-eager.out) of 2 rungs clean"
TAG=-eagerop CHUNK=8192 KV=70000 PGM=640 FIRST1=40000 FIRST4=10000 tests/judge_shape_repro.sh $T $N19 > logs/shape-${N}o-eager.out 2>&1
st "shape $N eager loading (Nov 19 flags, 8,192-row chunks) done: $(grep -c 'failed=0' logs/shape-${N}o-eager.out) of 2 rungs clean"
clean
st "queue j done; disk: $(df -h / | tail -1 | awk '{print $4}') free"
