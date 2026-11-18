#!/usr/bin/env bash
# (copy of chain_W3.sh for trees WITHOUT the pipelined SP collectives: no RIG_LOG_SP_PIPELINE switch, and the flags-off
# and 16K references are snap-N1's dumps (lrS1-a, r16-a: contiguous SP layout) instead of snap-V4's / snap-R1's)
# Validation chain for candidate W3 = snap-W2 (patch-U's replicated o_proj + lending v2 + warm-up + diet a / c / c3 / c4)
# + route rows v2 (one route-row launch per rank and pass) + diet item b (the Muse expert rebalancer wiring REMOVED:
# --enable-eplb, the expert-distribution recorder and the balancedness report assert at startup, so no step passes
# them, and validate_tree.sh's rebalancer pair and tests/run_eplb*.sh cannot run on this tree).
#   chain_W3.sh [TREE]   TREE: host or container path of the built tree (default /work/serving/snap-W3)
# Env: NAME (default W3; tags and log names), FLAGSET (the full flag list of the planned judge run, as "--flag k=v"
#      pairs or plain flags; K0-flags FAILS without it), SKIP_KERNEL=1, SKIP_SERVER=1, MEMCHECK_EXTRA=0 (no K9 / K10),
#      RUN_BLIND=1 (also the dummy wrong-rank-order control, blind by construction: information only)
#   e.g. FLAGSET="..." research/b65/chain/chain_W3.sh /work/serving/snap-W3 > rig/logs/chain-W3.out 2>&1
# One step after the other; each prints its rule and a line ">>> STEP VERDICT rule"; per-step output in
# rig/logs/chain-W3-*.out, the summary at the end and in rig/logs/chain-W3.done. README.md: what each step proves,
# what the rig cannot show, and the memory arithmetic behind the knobs below.
#   K0      static (CPU): tree markers (item b applied), rig-shim anchors, the judge flag set: NO rebalancer flag,
#           lending and the replicated o_proj present
#   K1-K10  kernel level: as chain_V5.sh (expert op vs snap-V4's dump, route table, lending ops / values and the
#           --break-scale NEGATIVE CONTROL, memcheck)
#   S1-S4   lending with the lending flag only: real-like 8K on / off, flags off vs snap-V4 (also shows item b left the
#           flags-off forward alone), wrong-expert and wrong-scale NEGATIVE CONTROLS     (overnight_nov15.sh W2 block)
#   S5      real-like 8K, replicated o_proj on / off and the wrong-rank-order NEGATIVE CONTROL (oproj_real_check.sh)
#   S6      real-like 8K, both flags + forced lending vs flags off                          (oproj_chain8.sh step 6)
#   S7      dummy 8K, replicated o_proj on / off                                            (oproj_chain8.sh step 1)
#   S8      dummy 16K chunks, both flags + forced lending vs snap-N1's dumps                (oproj_chain8.sh step 3)
#   S9      real-like 16K chunks, both flags + forced lending vs snap-R1's dumps            (overnight_nov15.sh real16k)
#   S10     4-rank multi-turn soak with both flags, prefill graphs to 2,048 rows            (oproj_chain8.sh step 4)
#   S11     4-rank multi-turn soak with the lending flag only                               (overnight_nov15.sh)
#   S12     validate_tree.sh without its rebalancer pair: TP1 pair vs wt-next, TP1 smoke, 4-rank soak (memcheck = K8)
#   S13     rebalancer steps: SKIPPED (item b); K0-flags and the lending steps replace them
#   S8 / S9 / S10 / S11 are the steps that ran snap-W2 out of memory or come close: memory knobs (README, "Memory").
set -euo pipefail
N=${NAME:-W3}
. "$(dirname "$(readlink -f "$0")")/chain_lib.sh"
T=$(to_container "${1:-/work/serving/snap-$N}")   # CHECK: where the coordinator builds W3 (wt-i + research/b65/diet/W3.diff)
TH=$(to_host "$T")
n=${N,,}
cd $RIG
L=logs/chain-$N
[[ -d $TH/python/sglang ]] || { echo "no python/sglang under $TH"; exit 2; }
docker exec okc-serve true || { echo "okc-serve is not running (rig/restore.sh)"; exit 2; }

# Memory knobs (README, "Memory"): none changes a compared pass. 8K real-like pairs: a 100K-token pool instead of the
# runner's 200K (4 prompts = 36,396 tokens). 16K pairs: prefill graphs to 640 rows (every compared pass of >= 8,192
# rows is eager at any ceiling, the 616-row tail still pads to the 640 graph), decode graphs for <= 8 requests (the
# pairs decode one at a time), the smallest pool that holds every prompt. Soaks: decode graphs for <= 16 requests (16
# conversations: every batch keeps its graph size), 380K-token pool (peak use 352K in soak-bothW2 / lendV4).
KV8=100000
PGM16=640; DEC16="--cuda-graph-max-bs-decode 8"; KV16D=40000; KV16R=50000
PGM16_RETRY=256; DEC16_RETRY="--cuda-graph-max-bs-decode 1"
SOAK_DEC="--cuda-graph-max-bs-decode 16"; SOAK_KV=380000; SOAK_KV_RETRY=360000
SHIM="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1"
LEND="--layernorm-sp-lend-experts"
OPROJ="--layernorm-sp-replicate-o-proj"
LR=1300,9000,20000,6000   # lending_chain10.sh's prompts: 8,192-row passes and a 6,000-row one at the 5,120-row floor
LO=1300,9000,20000        # oproj_real_check.sh's prompts
L8=300,1300,6000,9000,4x800,20000   # oproj_chain8.sh's dummy prompts
echo "chain $N: tree $T, started $(date -u +%T)"

header "K0 static checks (CPU only)"
tree_markers K0-tree W3
shim_anchors K0-shim RIG_SHARED_GPU=1 RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LEND_BREAK=1 \
  RIG_LEND_BREAK_SCALE=1 RIG_OPROJ_BREAK=1 RIG_LOG_OPROJ=1
flagset_check K0-flags W3

if [[ ${SKIP_KERNEL:-0} == 1 ]]; then verdict K1-K10 SKIP "SKIP_KERNEL=1"
else
  ./ctl.sh stop > /dev/null 2>&1 || true   # a running server holds the GPU lock the kernel tests wait for
  kernel_steps
fi

server_steps() {
  header "S1 real-like 8K: snap-$N without / with $LEND, same tree, forced lending"
  RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 EXTRA_ENV_MORE="$SHIM" TAG=-q$N PGM=2048 MAX_TOTAL_TOKENS=$KV8 FLAGS_MORE_B="$LEND" \
    tests/run_sp_tree_pair.sh 4 -e128-real $T $T $LR 24 > $L-s1-lend8k.out 2>&1 || true
  st=0; why=$(pair_clean $L-s1-lend8k.out sppair-tp4-e128-real-q$N "a b" "SPPAIR done") || st=$?
  mem_report S1-mem logs/sppair-tp4-e128-real-q$N/server-b.log 4.6
  if gate S1-run $st "$why"; then
    lent S1-loans logs/sppair-tp4-e128-real-q$N/server-b.log
    checker S1-slice "lending on vs off, first layer of every pass >= 5,120 rows: no row above 0.02 (lent rows differ by rounding: <= 4.6e-3 on V3 / V4)" \
      $L-s1-lend8k.out docker exec okc-serve python3 $TESTS/lending_slice_check.py $D/sppair-tp4-e128-real-q$N-a \
      $D/sppair-tp4-e128-real-q$N-b --min-rows 5120
  fi

  header "S2 real-like 8K, flags off: snap-$N vs snap-N1 (first layer; whole tensors for information)"
  if need S2 $HD/sppair-tp4-e128-real-lrS1-a $HD/sppair-tp4-e128-real-q$N-a; then
    checker S2-flagsoff "flags off vs snap-N1 flags off, first layer of every pass >= 1,024 rows: no row above 0.02 (only rows whose expert changes kernel path with the launch size may differ; item b's removal of the expert-location lookups must change nothing)" \
      $L-s2-flagsoff.out docker exec okc-serve python3 $TESTS/lending_slice_check.py $D/sppair-tp4-e128-real-lrS1-a \
      $D/sppair-tp4-e128-real-q$N-a --min-rows 1024
    docker exec okc-serve python3 $TESTS/hidden_diff.py $D/sppair-tp4-e128-real-lrS1-a $D/sppair-tp4-e128-real-q$N-a \
      --shards 4 --tol 1e-12 >> $L-s2-flagsoff.out 2>&1 || true
    verdict S2-bitwise INFO "dumps bit-identical to snap-N1: $(count 'rel L2 0.00e\+00  worst row 0.00e\+00' $L-s2-flagsoff.out) of $(count '^(hs|aux)-[0-9]+\.pt: rows' $L-s2-flagsoff.out) (passes whose calls were one launch before stay identical; the rest differ by rounding, amplified by later layers)"
  fi

  header "S3 real-like 8K NEGATIVE CONTROL: the borrower pulls the wrong expert (shim RIG_LEND_BREAK), must be far off"
  if need S3 $HD/sppair-tp4-e128-real-q$N-a; then
    RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 EXTRA_ENV_MORE="$SHIM RIG_LEND_BREAK=1" TAG=-qc$N PGM=2048 MAX_TOTAL_TOKENS=$KV8 \
      REUSE_A=-q$N FLAGS_MORE_B="$LEND" tests/run_sp_tree_pair.sh 4 -e128-real $T $T $LR 24 > $L-s3-wrongexpert.out 2>&1 || true
    st=0; why=$(pair_clean $L-s3-wrongexpert.out sppair-tp4-e128-real-qc$N b "SPPAIR done") || st=$?
    if gate S3-run $st "$why"; then
      checker S3-control "control far off (> 100 rows above 0.02 per pass): S1 sees a wrong borrowed expert" \
        $L-s3-wrongexpert.out docker exec okc-serve python3 $TESTS/lending_slice_check.py $D/sppair-tp4-e128-real-q$N-a \
        $D/sppair-tp4-e128-real-qc$N-b --min-rows 5120 --expect wrong
    fi
  fi

  header "S4 sign-scale model (-e128-reals): lending on / off, then the borrowed expert with another expert's scale"
  RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 EXTRA_ENV_MORE="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1" TAG=-g$N PGM=2048 \
    MAX_TOTAL_TOKENS=$KV8 FLAGS_MORE_B="$LEND" tests/run_sp_tree_pair.sh 4 -e128-reals $T $T 1300,9000 24 > $L-s4-scales.out 2>&1 || true
  st=0; why=$(pair_clean $L-s4-scales.out sppair-tp4-e128-reals-g$N "a b" "SPPAIR done") || st=$?
  if gate S4-run $st "$why"; then
    lent S4-loans logs/sppair-tp4-e128-reals-g$N/server-b.log
    checker S4-scales "lending on vs off with gate_up scales +1 / -1 per expert: first layer, no row above 0.02" \
      $L-s4-scales.out docker exec okc-serve python3 $TESTS/lending_slice_check.py $D/sppair-tp4-e128-reals-g$N-a \
      $D/sppair-tp4-e128-reals-g$N-b --min-rows 5120
    RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 EXTRA_ENV_MORE="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LEND_BREAK_SCALE=1" \
      TAG=-gc$N PGM=2048 MAX_TOTAL_TOKENS=$KV8 REUSE_A=-g$N FLAGS_MORE_B="$LEND" \
      tests/run_sp_tree_pair.sh 4 -e128-reals $T $T 1300,9000 24 > $L-s4-wrongscale.out 2>&1 || true
    st=0; why=$(pair_clean $L-s4-wrongscale.out sppair-tp4-e128-reals-gc$N b "SPPAIR done") || st=$?
    if gate S4-control-run $st "$why"; then
      checker S4-control "NEGATIVE CONTROL (another expert's scale) far off: S4-scales sees a wrong scale lookup" \
        $L-s4-wrongscale.out docker exec okc-serve python3 $TESTS/lending_slice_check.py $D/sppair-tp4-e128-reals-g$N-a \
        $D/sppair-tp4-e128-reals-gc$N-b --min-rows 5120 --expect wrong
    fi
  fi

  header "S5 real-like 8K: snap-$N without / with $OPROJ, then the wrong-rank-order NEGATIVE CONTROL (shim RIG_OPROJ_BREAK)"
  RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 EXTRA_ENV_MORE="RIG_LOG_OPROJ=1" TAG=-p$N PGM=2048 MAX_TOTAL_TOKENS=$KV8 \
    FLAGS_MORE_B="$OPROJ" tests/run_sp_tree_pair.sh 4 -e128-real $T $T $LO 24 > $L-s5-oproj-real.out 2>&1 || true
  st=0; why=$(pair_clean $L-s5-oproj-real.out sppair-tp4-e128-real-p$N "a b" "SPPAIR done") || st=$?
  if gate S5-run $st "$why"; then
    exchanged S5-exchanges logs/sppair-tp4-e128-real-p$N/server-b.log
    checker S5-oproj "replicated o_proj on vs off, first layer: at most 10% of rows far off (routing-tie flips; U1: 3.2-3.4%), the rest rounding" \
      $L-s5-oproj-real.out docker exec okc-serve python3 $TESTS/first_layer_stats.py $D/sppair-tp4-e128-real-p$N-a \
      $D/sppair-tp4-e128-real-p$N-b --max-off 0.10
    RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 EXTRA_ENV_MORE="RIG_OPROJ_BREAK=1" TAG=-pc$N PGM=2048 MAX_TOTAL_TOKENS=$KV8 \
      REUSE_A=-p$N FLAGS_MORE_B="$OPROJ" tests/run_sp_tree_pair.sh 4 -e128-real $T $T $LO 24 > $L-s5-wrongorder.out 2>&1 || true
    st=0; why=$(pair_clean $L-s5-wrongorder.out sppair-tp4-e128-real-pc$N b "SPPAIR done") || st=$?
    if gate S5-control-run $st "$why"; then
      checker S5-control "NEGATIVE CONTROL (head outputs in the wrong rank order): at least 90% of rows far off (U1: 100%)" \
        $L-s5-wrongorder.out docker exec okc-serve python3 $TESTS/first_layer_stats.py $D/sppair-tp4-e128-real-p$N-a \
        $D/sppair-tp4-e128-real-pc$N-b --min-off 0.90
    fi
  fi

  header "S6 real-like 8K: both flags + forced lending vs flags off (S5's run a)"
  if need S6 $HD/sppair-tp4-e128-real-p$N-a; then
    RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 EXTRA_ENV_MORE="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LOG_OPROJ=1" TAG=-r$N \
      PGM=2048 MAX_TOTAL_TOKENS=$KV8 REUSE_A=-p$N FLAGS_MORE_B="$OPROJ $LEND" \
      tests/run_sp_tree_pair.sh 4 -e128-real $T $T $LO 24 > $L-s6-both8k.out 2>&1 || true
    st=0; why=$(pair_clean $L-s6-both8k.out sppair-tp4-e128-real-r$N b "SPPAIR done") || st=$?
    mem_report S6-mem logs/sppair-tp4-e128-real-r$N/server-b.log 4.6
    if gate S6-run $st "$why"; then
      lent S6-loans logs/sppair-tp4-e128-real-r$N/server-b.log
      exchanged S6-exchanges logs/sppair-tp4-e128-real-r$N/server-b.log
      checker S6-both "both flags vs none, first layer: at most 10% of rows far off (tie flips), the rest rounding" \
        $L-s6-both8k.out docker exec okc-serve python3 $TESTS/first_layer_stats.py $D/sppair-tp4-e128-real-p$N-a \
        $D/sppair-tp4-e128-real-r$N-b --max-off 0.10
      docker exec okc-serve python3 $TESTS/aux_slices_diff.py $D/sppair-tp4-e128-real-p$N-a $D/sppair-tp4-e128-real-r$N-b \
        >> $L-s6-both8k.out 2>&1 || true
      verdict S6-layers INFO "per-layer errors in $L-s6-both8k.out (aux_slices_diff: rounding grows layer by layer on random weights)"
    fi
  fi

  header "S7 dummy 8K: snap-$N without / with $OPROJ (attention carries real values; experts output ~0)"
  EXTRA_ENV_MORE="RIG_LOG_OPROJ=1" TAG=-o$N PGM=2048 FLAGS_MORE_B="$OPROJ" \
    tests/run_sp_tree_pair.sh 4 -e128h64 $T $T $L8 48 > $L-s7-oproj-dummy.out 2>&1 || true
  st=0; why=$(pair_clean $L-s7-oproj-dummy.out sppair-tp4-e128h64-o$N "a b" "SPPAIR done") || st=$?
  if gate S7-run $st "$why"; then
    exchanged S7-exchanges logs/sppair-tp4-e128h64-o$N/server-b.log
    checker S7-oproj "first layer of passes >= 4,096 rows: at most 10% far off (U1 / W2: rounding only, max 1.4e-3; the whole-tensor FAIL the runner prints is the random model amplifying rounding)" \
      $L-s7-oproj-dummy.out docker exec okc-serve python3 $TESTS/first_layer_stats.py $D/sppair-tp4-e128h64-o$N-a \
      $D/sppair-tp4-e128h64-o$N-b --max-off 0.10
    if [[ ${RUN_BLIND:-0} == 1 ]]; then
      EXTRA_ENV_MORE="RIG_OPROJ_BREAK=1" TAG=-ob$N PGM=2048 REUSE_A=-o$N FLAGS_MORE_B="$OPROJ" \
        tests/run_sp_tree_pair.sh 4 -e128h64 $T $T $L8 48 > $L-s7-blind.out 2>&1 || true
      docker exec okc-serve python3 $TESTS/first_layer_stats.py $D/sppair-tp4-e128h64-o$N-a $D/sppair-tp4-e128h64-ob$N-b \
        --min-off 0.90 >> $L-s7-blind.out 2>&1 || true
      verdict S7-blind INFO "dummy wrong-rank-order control: $(tail -n 1 $L-s7-blind.out | cut -c1-120) (blind by construction: dummy shards are seeded alike on every rank; S5-control is the real one)"
    fi
  fi

  header "S8 dummy 16K chunks: snap-N1's dumps (p2x) vs snap-$N with both flags and forced lending (snap-W2 ran out of memory here)"
  s8() {  # s8 PGM DECODE_FLAG: oproj_chain8.sh's step 3 with the 16K memory knobs
    MAX_TOTAL_TOKENS=$KV16D EXTRA_ENV_MORE="RIG_LOG_OPROJ=1 RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1" \
      TAG=-ox$N CHUNK=16384 PGM=$1 REUSE_A=-p2x FLAGS_MORE_B="$OPROJ $LEND $2" \
      tests/run_sp_tree_pair.sh 4 -e128h64 $S/snap-N1 $T 17000,20000 24 > $L-s8-dummy16k.out 2>&1 || true
  }
  if need S8 $HD/sppair-tp4-e128h64-p2x-a; then
    s8 $PGM16 "$DEC16"
    if oom_in sppair-tp4-e128h64-ox$N b; then
      echo "CUDA OOM: once more with prefill graphs to $PGM16_RETRY rows and decode graphs for 1 request"
      cp $L-s8-dummy16k.out $L-s8-dummy16k.oom1.out; cp logs/sppair-tp4-e128h64-ox$N/server-b.log logs/sppair-tp4-e128h64-ox$N/server-b.oom1.log
      s8 $PGM16_RETRY "$DEC16_RETRY"
    fi
    st=0; why=$(pair_clean $L-s8-dummy16k.out sppair-tp4-e128h64-ox$N b "SPPAIR done") || st=$?
    mem_report S8-mem logs/sppair-tp4-e128h64-ox$N/server-b.log 16.0
    if gate S8-run $st "$why"; then
      lent S8-loans logs/sppair-tp4-e128h64-ox$N/server-b.log
      exchanged S8-exchanges logs/sppair-tp4-e128h64-ox$N/server-b.log
      checker S8-first "16,384-row passes vs snap-N1, first layer: at most 10% of rows far off (U1: rounding only, 15,554 of 16,384 rows)" \
        $L-s8-dummy16k.out docker exec okc-serve python3 $TESTS/first_layer_stats.py $D/sppair-tp4-e128h64-p2x-a \
        $D/sppair-tp4-e128h64-ox$N-b --min-rows 8192 --max-off 0.10
    fi
  fi

  header "S9 real-like 16K chunks: snap-N1's dumps (r16-a) vs snap-$N with both flags and forced lending"
  s9() {  # s9 PGM DECODE_FLAG: overnight_nov15.sh's real16k for W2 with the 16K memory knobs
    RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto MAX_TOTAL_TOKENS=$KV16R CHUNK=16384 PGM=$1 TOL=1e9 TAG=-${n}16 REUSE_A=-r16 \
      EXTRA_ENV_MORE="$SHIM RIG_LOG_OPROJ=1" FLAGS_MORE_B="$LEND $OPROJ $2" \
      tests/run_sp_tree_pair.sh 4 -e128-real $S/snap-N1 $T 12000,17000,20000 24 > $L-s9-real16k.out 2>&1 || true
  }
  if need S9 $HD/sppair-tp4-e128-real-r16-a; then
    s9 $PGM16 "$DEC16"
    if oom_in sppair-tp4-e128-real-${n}16 b; then
      echo "CUDA OOM: once more with prefill graphs to $PGM16_RETRY rows and decode graphs for 1 request"
      cp $L-s9-real16k.out $L-s9-real16k.oom1.out; cp logs/sppair-tp4-e128-real-${n}16/server-b.log logs/sppair-tp4-e128-real-${n}16/server-b.oom1.log
      s9 $PGM16_RETRY "$DEC16_RETRY"
    fi
    st=0; why=$(pair_clean $L-s9-real16k.out sppair-tp4-e128-real-${n}16 b "SPPAIR done") || st=$?
    mem_report S9-mem logs/sppair-tp4-e128-real-${n}16/server-b.log 14.5
    if gate S9-run $st "$why"; then
      lent S9-loans logs/sppair-tp4-e128-real-${n}16/server-b.log
      exchanged S9-exchanges logs/sppair-tp4-e128-real-${n}16/server-b.log
      checker S9-first "16,384-row passes vs snap-N1, first layer: at most 10% of rows far off (U1: 3.1-3.2% tie flips), the rest rounding" \
        $L-s9-real16k.out docker exec okc-serve python3 $TESTS/first_layer_stats.py $D/sppair-tp4-e128-real-r16-a \
        $D/sppair-tp4-e128-real-${n}16-b --min-rows 8192 --max-off 0.10
    fi
  fi

  header "S10 4-rank multi-turn soak with both flags (16 conversations x 3 turns, 20,000-token first turns, graphs to 2,048 rows)"
  s10() {  # s10 POOL: oproj_chain8.sh's step 4 with the soak memory knobs
    CHUNKED_PREFILL=8192 PREFILL_GRAPH_MAX=2048 MAX_TOTAL_TOKENS=$1 TAG=-both$N \
      EXTRA_ENV="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LOG_OPROJ=1" \
      FLAGS="--enable-layernorm-sp --min-free-slots-delay 12 --layernorm-sp-min-tokens 1024 $LEND $OPROJ $SOAK_DEC" \
      tests/run_verify_attn.sh 4 $T -e128h64 16 3 20000 > $L-s10-bothsoak.out 2>&1 || true
  }
  s10 $SOAK_KV
  if oom_in vattn-tp4-e128h64-both$N ""; then
    echo "CUDA OOM: once more with a $SOAK_KV_RETRY-token pool"
    cp $L-s10-bothsoak.out $L-s10-bothsoak.oom1.out; s10 $SOAK_KV_RETRY
  fi
  st=0; why=$(soak_clean $L-s10-bothsoak.out vattn-tp4-e128h64-both$N "VATTN done" 48) || st=$?
  mem_report S10-mem logs/vattn-tp4-e128h64-both$N/server.log 4.6
  if gate S10 $st "$why"; then
    verdict S10 PASS "$why: every request of the both-flags soak completed"
    lent S10-loans logs/vattn-tp4-e128h64-both$N/server.log
    exchanged S10-exchanges logs/vattn-tp4-e128h64-both$N/server.log
  fi

  header "S11 4-rank multi-turn soak with $LEND only"
  s11() {  # s11 POOL: overnight_nov15.sh's W2 lending soak with the soak memory knobs
    CHUNKED_PREFILL=8192 PREFILL_GRAPH_MAX=2048 MAX_TOTAL_TOKENS=$1 TAG=-lend$N EXTRA_ENV="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1" \
      FLAGS="--enable-layernorm-sp --min-free-slots-delay 12 --layernorm-sp-min-tokens 1024 $LEND $SOAK_DEC" \
      tests/run_verify_attn.sh 4 $T -e128h64 16 3 20000 > $L-s11-lendsoak.out 2>&1 || true
  }
  s11 $SOAK_KV
  if oom_in vattn-tp4-e128h64-lend$N ""; then
    echo "CUDA OOM: once more with a $SOAK_KV_RETRY-token pool"
    cp $L-s11-lendsoak.out $L-s11-lendsoak.oom1.out; s11 $SOAK_KV_RETRY
  fi
  st=0; why=$(soak_clean $L-s11-lendsoak.out vattn-tp4-e128h64-lend$N "VATTN done" 48) || st=$?
  mem_report S11-mem logs/vattn-tp4-e128h64-lend$N/server.log 4.6
  if gate S11 $st "$why"; then
    verdict S11 PASS "$why: every request of the lending soak completed"
    lent S11-loans logs/vattn-tp4-e128h64-lend$N/server.log
  fi

  header "S12a validate_tree.sh step 1: TP1 pair against wt-next (greedy tokens must match)"
  TAG=-c$N tests/run_tree_pair.sh 1 -rank32 /work/serving/wt-next $T 300,1300,6000,4x800,20000 96 > $L-s12a-pair.out 2>&1 || true
  st=0; why=$(pair_clean $L-s12a-pair.out pair-tp1-rank32-c$N "a b" "PAIR done") || st=$?
  if gate S12a $st "$why"; then
    tail -n 4 $L-s12a-pair.out | cut -c1-160
    if grep -qx PASS $L-s12a-pair.out && ! grep -qx FAIL $L-s12a-pair.out; then
      verdict S12a PASS "TP1 greedy continuations equal wt-next's for 300 / 1,300 / 6,000 / 4x800 / 20,000-token prompts"
    else verdict S12a FAIL "sp_compare diff did not PASS ($L-s12a-pair.out)"; fi
  fi
  header "S12b validate_tree.sh step 2: TP1 smoke, 6 conversations x 3 turns, 20,000-token first turns"
  TAG=-c$N tests/run_verify_attn.sh 1 $T -rank32 6 3 20000 > $L-s12b-smoke.out 2>&1 || true
  st=0; why=$(soak_clean $L-s12b-smoke.out vattn-tp1-rank32-c$N "VATTN done" 18) || st=$?
  if gate S12b $st "$why"; then verdict S12b PASS "$why"; fi
  header "S12c validate_tree.sh step 4: 4-rank soak, flags off, SP in graphs to 8,192 rows, slot threshold"
  CHUNKED_PREFILL=8192 PREFILL_GRAPH_MAX=8192 MAX_TOTAL_TOKENS=200000 TAG=-c$N \
    FLAGS="--enable-layernorm-sp --min-free-slots-delay 12 --layernorm-sp-min-tokens 1024" \
    tests/run_verify_attn.sh 4 $T -e128h64 16 3 9000 > $L-s12c-soak.out 2>&1 || true
  st=0; why=$(soak_clean $L-s12c-soak.out vattn-tp4-e128h64-c$N "VATTN done" 48) || st=$?
  if gate S12c $st "$why"; then verdict S12c PASS "$why"; fi

  verdict S13-eplb SKIP "item b removed the rebalancer: validate_tree.sh step 3 (run_eplb.sh), run_eplb_soak.sh, soak_eplb_stop_rule.sh, test_eplb_swap.py, run_place_pair.sh do not apply (they fail at startup or compare two identical runs); K0-flags (no rebalancer flag) and S1-S4 / S6 / S8-S11 (lending) replace them"
}

if [[ ${SKIP_SERVER:-0} == 1 ]]; then verdict S1-S13 SKIP "SKIP_SERVER=1"; else server_steps; fi
./ctl.sh stop > /dev/null 2>&1 || true
summary $N
