#!/usr/bin/env bash
# Rig queue of Nov 16, thirteenth version: the full validation of CE5 (= X14's kernels + the timed warm-up + the
# pulled qkv gather behind --layernorm-sp-pull-gather), as one tree for Nov 18 / 19. Waits for the pull chain
# (tests/chain/chain_pull.sh) to finish, then: the 16-m-tile A/B, two judge-twin runs (a 74K prompt for the
# attention time by context, and the pull flag), the rung steps of queue k on this tree plus one with the pull
# flag, then queue l's steps. Flag sets: "Nov 18" = lending + 4 replica rows, "Nov 19" = + replicated o_proj with
# 2 replica rows, "pull" = Nov 19 + --layernorm-sp-pull-gather.
cd /home/ubuntu/okc-work/serving/rig
N=CE5; T=/work/serving/snap-$N
BASEF="--flag swa-full-tokens-ratio=0.15 --flag hicache-size=80 --flag enable-layernorm-sp --flag cuda-graph-max-bs-prefill=2048 --flag min-free-slots-delay=12"
N18="--layernorm-sp-lend-experts --layernorm-sp-expert-replicas 4"
N19="--layernorm-sp-lend-experts --layernorm-sp-replicate-o-proj --layernorm-sp-expert-replicas 2"
st() { echo "$1 $(date -u +%T)" >> logs/chain-np.status; }
clean() { docker exec okc-serve bash -c 'cd /work/serving/rig/hid && for d in *; do case "$d" in rr2|v7cmp|sppair-tp4-e128-real-r16-a|sppair-tp4-e128-real-r16-b|sppair-tp4-e128-real-qV4-a|sppair-tp4-e128h64-p2x-a|sppair-tp4-e128-real-lnR1-b|sppair-tp4-e128-real-w216-b|sppair-tp4-e128-real-v416-b|sppair-tp4-e128-real-lrS1-a|sppair-tp4-e128-real-qV7-a|sppair-tp4-e128-real-v716-b) ;; *) rm -rf "$d";; esac; done'; }
free() { grep -m1 'GPU MiB per rank at ready' "$1" | sed 's/.*| //'; }

PULL="$N19 --layernorm-sp-pull-gather 1"
until grep -q "chain_pull $N done" logs/chain-$N-pull.summary 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
st "queue m started on $N $(sha256sum ../patch-$N.diff | cut -c1-16); pull chain: $(grep -c PASS logs/chain-$N-pull.summary) PASS lines"
# The pair steps of the pull chain that ran out of memory, again with lazy CUDA module loading: the tree's eager
# loading under SP costs 2.2 GB per rank, 8.8 GB of the one card (the rungs below always ran lazy; the two eager
# rungs at the end test the eager mode itself). Loading mode does not change results.
export RIG_LAZY=1
# Step 3 again: 16,384-row chunks, lending + replicated o_proj without / with the pull flag, pool 45K.
MAX_TOTAL_TOKENS=45000 EXTRA_ENV_BOTH="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LOG_OPROJ=1" EXTRA_ENV_MORE="RIG_LOG_PULL=1" TAG=-plz$N \
  CHUNK=16384 PGM=640 FLAGS_MORE="--layernorm-sp-lend-experts --layernorm-sp-replicate-o-proj" FLAGS_MORE_B="--layernorm-sp-pull-gather 1" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $T $T 17000,20000 24 > logs/chain-$N-pull.3s.out 2>&1
st "3s pair 16K, lending + o_proj without / with the pull flag (lazy loading): $(grep -v "^n=\|^batch " logs/chain-$N-pull.3s.out | tail -4 | cut -c1-110 | tr '\n' ';') out-of-memory lines a / b: $(grep -c "CUDA out of memory" logs/sppair-tp4-e128h64-plz$N/server-a.log) / $(grep -c "CUDA out of memory" logs/sppair-tp4-e128h64-plz$N/server-b.log); $(grep -h "rig: pulled qkv gathers\|rig: expert lending\|rig: replicated o_proj" logs/sppair-tp4-e128h64-plz$N/server-b.log | tail -3 | sed 's/.*rig: //' | cut -c1-60 | tr '\n' ';')"
# Step 5 again: real-like weights, lending without / with the pull flag.
MAX_TOTAL_TOKENS=45000 RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 EXTRA_ENV_BOTH="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1" EXTRA_ENV_MORE="RIG_LOG_PULL=1" \
  TAG=-plq$N PGM=640 FLAGS_MORE="--layernorm-sp-lend-experts" FLAGS_MORE_B="--layernorm-sp-pull-gather 1" \
  tests/run_sp_tree_pair.sh 4 -e128-real $T $T 1300,9000,20000 24 > logs/chain-$N-pull.5r.out 2>&1
st "5r real-like weights, lending without / with the pull flag: $(grep -v "^n=\|^batch " logs/chain-$N-pull.5r.out | tail -3 | cut -c1-110 | tr '\n' ';') first layer $(docker exec okc-serve python3 /work/serving/rig/tests/hidden_diff.py /work/serving/rig/hid/sppair-tp4-e128-real-plq$N-a /work/serving/rig/hid/sppair-tp4-e128-real-plq$N-b --shards 4 --tol 1e-3 2>&1 | tail -1 | cut -c1-60); out-of-memory lines a / b: $(grep -c "CUDA out of memory" logs/sppair-tp4-e128-real-plq$N/server-a.log) / $(grep -c "CUDA out of memory" logs/sppair-tp4-e128-real-plq$N/server-b.log); pulled: $(grep -h "rig: pulled qkv gathers" logs/sppair-tp4-e128-real-plq$N/server-b.log | tail -1 | sed 's/.*rig: //' | cut -c1-50)"
B=/work/serving/snap-CE5 bash ../research/b77/w16/ab_w16.sh > logs/ab-w16.out 2>&1
st "16-m-tile A/B (X13 vs CE5 kernels): $(grep "^round\|A -> B\|A1 -> B1\|x0\|x1" logs/ab-w16.out | tail -6 | cut -c1-150 | tr "\n" ";")"
PROMPTS="20000 74160" KV=100000 NSYS=1 WRAP="nsys launch --session-new=twin -t cuda,nvtx" tests/twin_run.sh $T ce5-long --enable-layernorm-sp > logs/twin-ce5-long.out 2>&1
st "twin 74K prompt on $N exit $?"
PROMPTS="20000 20000" NSYS=1 WRAP="nsys launch --session-new=twin -t cuda,nvtx" tests/twin_run.sh $T ce5-ag --enable-layernorm-sp > logs/twin-ce5-ag.out 2>&1
PROMPTS="20000 20000" NSYS=1 WRAP="nsys launch --session-new=twin -t cuda,nvtx" EXTRA_ENV="RIG_LOG_PULL=1" tests/twin_run.sh $T ce5-pull --enable-layernorm-sp --layernorm-sp-pull-gather 1 > logs/twin-ce5-pull.out 2>&1
st "twin pair (all-gather / pulled) on $N exit $?"
TAG=-rep4 KV=100000 PGM=640 FIRST4=13000 EXTRA_ENV="RIG_LOG_REPLICAS=1" tests/judge_shape_repro.sh $T $N18 > logs/shape-$N.out 2>&1
st "shape $N (Nov 18 flags: 4 replica rows; $(free logs/shape-$N.out)) done: $(grep -c 'failed=0' logs/shape-$N.out) of 2 rungs clean; fills $(grep -c 'rig: replicas filled' logs/shape-snap-$N-rep4/server.log)"
TAG=-op2 KV=95000 PGM=640 FIRST4=10000 EXTRA_ENV="RIG_LOG_REPLICAS=1 RIG_LOG_OPROJ=1" tests/judge_shape_repro.sh $T $N19 > logs/shape-${N}o.out 2>&1
st "shape $N (Nov 19 flags: o_proj + 2 replica rows; $(free logs/shape-${N}o.out)) done: $(grep -c 'failed=0' logs/shape-${N}o.out) of 2 rungs clean; fills $(grep -c 'rig: replicas filled' logs/shape-snap-$N-op2/server.log); o_proj exchanges logged $(grep -c 'rig: replicated o_proj' logs/shape-snap-$N-op2/server.log)"
TAG=-pull KV=95000 PGM=640 FIRST4=10000 EXTRA_ENV="RIG_LOG_REPLICAS=1 RIG_LOG_OPROJ=1 RIG_LOG_PULL=1" tests/judge_shape_repro.sh $T $PULL > logs/shape-${N}p.out 2>&1
st "shape $N (pull flags; $(free logs/shape-${N}p.out)) done: $(grep -c 'failed=0' logs/shape-${N}p.out) of 2 rungs clean; pulled gathers logged $(grep -c 'rig: pulled qkv' logs/shape-snap-$N-pull/server.log); $(grep -h 'SP g of' logs/shape-snap-$N-pull/server.log | head -1 | sed 's/.*SP g of/SP g of/' | cut -c1-90)"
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
TAG=-c16op2 RUNGS=16 FIRST4=4000 TURNS=6 KV=80000 PGM=640 CHUNK=8192 EXTRA_ENV="RIG_LOG_REPLICAS=1 RIG_LOG_OPROJ=1 RIG_LOG_PULL=1" tests/judge_shape_repro.sh $T $PULL > logs/shape16-${N}p.out 2>&1
st "shape16 $N (pull flags, 8,192-row chunks; $(free logs/shape16-${N}p.out)) done: $(grep 'rung 16' logs/shape16-${N}p.out | cut -c1-110)"
NO_HICACHE=1 TAG=-c16rep4T RUNGS=16 FIRST4=4000 TURNS=6 KV=80000 PGM=640 EXTRA_ENV="RIG_LOG_REPLICAS=1" tests/judge_shape_repro.sh $T $N18 > logs/shape16-$N.out 2>&1
st "shape16 $N (Nov 18 flags, no host tier; $(free logs/shape16-$N.out)) done: $(grep 'rung 16' logs/shape16-$N.out | cut -c1-110); tier lines in the log: $(grep -c -i 'hicache\|hierarchical' logs/shape-snap-$N-c16rep4T/server.log)"
NO_HICACHE=1 TAG=-rep4T KV=100000 PGM=640 FIRST4=13000 EXTRA_ENV="RIG_LOG_REPLICAS=1" tests/judge_shape_repro.sh $T $N18 > logs/shape-${N}T.out 2>&1
st "shape $N (Nov 18 flags, no host tier) done: $(grep -c 'failed=0' logs/shape-${N}T.out) of 2 rungs clean"
COLD=1 READY_S=2400 TAG=-cold KV=95000 PGM=640 FIRST4=10000 tests/judge_shape_repro.sh $T $PULL > logs/shape-$N-cold.out 2>&1
st "cold ladder $N (pull flags) done: $(grep -c 'failed=0' logs/shape-$N-cold.out) of 2 rungs clean"
unset RIG_LAZY
TAG=-eager CHUNK=8192 KV=60000 PGM=640 FIRST1=40000 FIRST4=6000 tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts --layernorm-sp-expert-replicas 2 > logs/shape-$N-eager.out 2>&1
st "shape $N eager loading (lending + 2 replica rows, 8,192-row chunks; $(free logs/shape-$N-eager.out)) done: $(grep -c 'failed=0' logs/shape-$N-eager.out) of 2 rungs clean"
TAG=-eagerop CHUNK=8192 KV=60000 PGM=640 FIRST1=40000 FIRST4=6000 tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts --layernorm-sp-replicate-o-proj --layernorm-sp-expert-replicas 1 --layernorm-sp-pull-gather 3 > logs/shape-${N}o-eager.out 2>&1
st "shape $N eager loading (lending + o_proj + 1 replica row + pull, 8,192-row chunks; $(free logs/shape-${N}o-eager.out)) done: $(grep -c 'failed=0' logs/shape-${N}o-eager.out) of 2 rungs clean"
clean
st "queue m done; disk: $(df -h / | tail -1 | awk '{print $4}') free"
