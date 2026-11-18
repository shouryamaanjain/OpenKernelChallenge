#!/usr/bin/env bash
# (copy of chain_V5.sh without the RIG_LOG_SP_PIPELINE switch: trees whose pipelining code is trimmed have no anchor for it)
# Validation chain for candidate V5 = wt-j (patch-V4 + route rows v2: one route-row launch per rank and pass) + diet
# items a / c / c3 / c4. A lending-only stack: no replicated o_proj; it keeps the expert rebalancer wiring (no item b),
# but item a removed the static placement, so --init-expert-location refuses to start.
#   chain_V5.sh [TREE]   TREE: host or container path of the built tree (default /work/serving/snap-V5)
# Env: NAME (default V5; tags and log names), FLAGSET (the full flag list of the planned judge run, as "--flag k=v"
#      pairs or plain flags; K0-flags FAILS without it), SKIP_KERNEL=1, SKIP_SERVER=1, MEMCHECK_EXTRA=0 (no K9 / K10),
#      RUN_EPLB_SOAK=0 (no S9)
#   e.g. FLAGSET="..." research/b65/chain/chain_V5.sh /work/serving/snap-V5 > rig/logs/chain-V5.out 2>&1
# One step after the other; each prints its rule and a line ">>> STEP VERDICT rule"; per-step output in
# rig/logs/chain-V5-*.out, the summary at the end and in rig/logs/chain-V5.done. README.md: what each step proves,
# what the rig cannot show, and the memory arithmetic behind the knobs below.
#   K0      static (CPU): tree markers, rig-shim anchors, the judge flag set (no rebalancer flag, lending present)
#   K1-K10  kernel level: expert op vs snap-V4's dump (rig/hid/rr2), route table, lending ops, lending values (4 ranks
#           8K / 16K, 8 ranks recorded routing) and the --break-scale NEGATIVE CONTROL, memcheck
#   S1      real-like 8K: lending off / on, same tree                                    (lending_chain10.sh real a/b)
#   S2      real-like 8K flags off vs snap-V4's flags-off dumps, first layer      (replaces "flag off == snap-R1 bitwise")
#   S3      real-like 8K NEGATIVE CONTROL: the borrower pulls the wrong expert          (lending_chain10.sh real c)
#   S4      sign-scale model: lending on / off and the wrong-scale NEGATIVE CONTROL     (lending_scales_check.sh)
#   S5      dummy 16K chunks with forced lending vs snap-N1's dumps                     (lending_chain10.sh 16K)
#   S6      real-like 16K chunks with forced lending vs snap-R1's dumps                 (overnight_nov15.sh real16k)
#   S7      4-rank multi-turn soak with lending, prefill graphs to 2,048 rows           (s1_chain.sh)
#   S8      validate_tree.sh without its rebalancer pair: TP1 pair vs wt-next, TP1 smoke, 4-rank soak (memcheck = K8)
#   S9      rebalancer soak (run_eplb_soak.sh as soak_eplb_stop_rule.sh at 0.999): run_eplb.sh cannot run here (README)
set -euo pipefail
N=${NAME:-V5}
. "$(dirname "$(readlink -f "$0")")/chain_lib.sh"
T=$(to_container "${1:-/work/serving/snap-$N}")   # CHECK: where the coordinator builds V5 (wt-j + research/b65/diet/V5.diff)
TH=$(to_host "$T")
n=${N,,}
cd $RIG
L=logs/chain-$N
[[ -d $TH/python/sglang ]] || { echo "no python/sglang under $TH"; exit 2; }
docker exec okc-serve true || { echo "okc-serve is not running (rig/restore.sh)"; exit 2; }

# Memory knobs (README, "Memory"): none changes a compared pass. 8K pairs: a 100K-token pool instead of the runner's
# 200K (4 prompts = 36,396 tokens). 16K pairs: prefill graphs to 640 rows (every compared pass of >= 8,192 rows is
# eager at any ceiling, the 616-row tail still pads to the 640 graph), decode graphs for <= 8 requests (the pairs
# decode one at a time), the smallest pool that holds every prompt. Soaks: decode graphs for <= 16 requests (16
# conversations: every batch keeps its graph size), 380K-token pool (peak use 352K in soak-bothW2 / lendV4).
KV8=100000
PGM16=640; DEC16="--cuda-graph-max-bs-decode 8"; KV16D=40000; KV16R=50000
PGM16_RETRY=256; DEC16_RETRY="--cuda-graph-max-bs-decode 1"
SOAK_DEC="--cuda-graph-max-bs-decode 16"; SOAK_KV=380000; SOAK_KV_RETRY=360000
SHIM="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1"
LEND="--layernorm-sp-lend-experts"
LR=1300,9000,20000,6000   # lending_chain10.sh's prompts: 8,192-row passes and a 6,000-row one at the 5,120-row floor
echo "chain $N: tree $T, started $(date -u +%T)"

header "K0 static checks (CPU only)"
tree_markers K0-tree V5
shim_anchors K0-shim RIG_SHARED_GPU=1 RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LEND_BREAK=1 \
  RIG_LEND_BREAK_SCALE=1
flagset_check K0-flags V5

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

  header "S2 real-like 8K, flags off: snap-$N vs snap-V4 (first layer; whole tensors for information)"
  if need S2 $HD/sppair-tp4-e128-real-qV4-a $HD/sppair-tp4-e128-real-q$N-a; then
    checker S2-flagsoff "flags off vs snap-V4 flags off, first layer of every pass >= 1,024 rows: no row above 0.02 (only rows whose expert changes kernel path with the launch size may differ, by rounding)" \
      $L-s2-flagsoff.out docker exec okc-serve python3 $TESTS/lending_slice_check.py $D/sppair-tp4-e128-real-qV4-a \
      $D/sppair-tp4-e128-real-q$N-a --min-rows 1024
    docker exec okc-serve python3 $TESTS/hidden_diff.py $D/sppair-tp4-e128-real-qV4-a $D/sppair-tp4-e128-real-q$N-a \
      --shards 4 --tol 1e-12 >> $L-s2-flagsoff.out 2>&1 || true
    verdict S2-bitwise INFO "dumps bit-identical to snap-V4: $(count 'rel L2 0.00e\+00  worst row 0.00e\+00' $L-s2-flagsoff.out) of $(count '^(hs|aux)-[0-9]+\.pt: rows' $L-s2-flagsoff.out) (passes whose calls were one launch before stay identical; the rest differ by rounding, amplified by later layers)"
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

  header "S5 dummy 16K chunks: snap-N1's dumps (p2x) vs snap-$N with forced lending"
  s5() {  # s5 PGM DECODE_FLAG: lending_chain10.sh's 16K step with the 16K memory knobs
    MAX_TOTAL_TOKENS=$KV16D EXTRA_ENV_MORE="$SHIM" TAG=-x$N CHUNK=16384 PGM=$1 REUSE_A=-p2x FLAGS_MORE_B="$LEND $2" \
      tests/run_sp_tree_pair.sh 4 -e128h64 $S/snap-N1 $T 17000,20000 24 > $L-s5-dummy16k.out 2>&1 || true
  }
  if need S5 $HD/sppair-tp4-e128h64-p2x-a; then
    s5 $PGM16 "$DEC16"; retried=0
    if oom_in sppair-tp4-e128h64-x$N b; then
      echo "CUDA OOM: once more with prefill graphs to $PGM16_RETRY rows and decode graphs for 1 request"
      cp $L-s5-dummy16k.out $L-s5-dummy16k.oom1.out; cp logs/sppair-tp4-e128h64-x$N/server-b.log logs/sppair-tp4-e128h64-x$N/server-b.oom1.log
      s5 $PGM16_RETRY "$DEC16_RETRY"; retried=1
    fi
    st=0; why=$(pair_clean $L-s5-dummy16k.out sppair-tp4-e128h64-x$N b "SPPAIR done") || st=$?
    mem_report S5-mem logs/sppair-tp4-e128h64-x$N/server-b.log 16.0
    if gate S5-run $st "$why"; then
      lent S5-loans logs/sppair-tp4-e128h64-x$N/server-b.log
      checker S5-dumps "every hs / aux dump of >= 8,192 rows within 0.02 of snap-N1's (hidden_diff's rule; the dummy's experts output ~0: attention, SP and lending plumbing)" \
        $L-s5-dummy16k.out dumps_close $D/sppair-tp4-e128h64-p2x-a $D/sppair-tp4-e128h64-x$N-b 0.02 8192
      if [[ $retried == 0 ]]; then
        checker S5-greedy "greedy continuations equal snap-N1's (first token, top-5, |dlogprob| < 0.05)" $L-s5-dummy16k.out \
          docker exec okc-serve python3 $TESTS/sp_compare.py diff /work/serving/rig/logs/sppair-tp4-e128h64-p2x/rec-a.json \
          /work/serving/rig/logs/sppair-tp4-e128h64-x$N/rec-b.json
      else verdict S5-greedy INFO "not judged after the retry: its 616-row tail ran eagerly, snap-N1's in the 640-row graph"; fi
    fi
  fi

  header "S6 real-like 16K chunks: snap-R1's dumps (r16-b) vs snap-$N with forced lending"
  s6() {  # s6 PGM DECODE_FLAG: overnight_nov15.sh's real16k with the 16K memory knobs
    RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto MAX_TOTAL_TOKENS=$KV16R CHUNK=16384 PGM=$1 TOL=1e9 TAG=-${n}16 REUSE_A=-r16 \
      EXTRA_ENV_MORE="$SHIM" FLAGS_MORE_B="$LEND $2" \
      tests/run_sp_tree_pair.sh 4 -e128-real $S/snap-N1 $T 12000,17000,20000 24 > $L-s6-real16k.out 2>&1 || true
  }
  if need S6 $HD/sppair-tp4-e128-real-r16-b; then
    s6 $PGM16 "$DEC16"
    if oom_in sppair-tp4-e128-real-${n}16 b; then
      echo "CUDA OOM: once more with prefill graphs to $PGM16_RETRY rows and decode graphs for 1 request"
      cp $L-s6-real16k.out $L-s6-real16k.oom1.out; cp logs/sppair-tp4-e128-real-${n}16/server-b.log logs/sppair-tp4-e128-real-${n}16/server-b.oom1.log
      s6 $PGM16_RETRY "$DEC16_RETRY"
    fi
    st=0; why=$(pair_clean $L-s6-real16k.out sppair-tp4-e128-real-${n}16 b "SPPAIR done") || st=$?
    mem_report S6-mem logs/sppair-tp4-e128-real-${n}16/server-b.log 14.5
    if gate S6-run $st "$why"; then
      lent S6-loans logs/sppair-tp4-e128-real-${n}16/server-b.log
      checker S6-slice "16,384-row passes vs snap-R1: first layer, no row above 0.02 (lent rows and path-changed experts' rows differ by rounding)" \
        $L-s6-real16k.out docker exec okc-serve python3 $TESTS/lending_slice_check.py $D/sppair-tp4-e128-real-r16-b \
        $D/sppair-tp4-e128-real-${n}16-b --min-rows 8192
    fi
  fi

  header "S7 4-rank multi-turn soak with $LEND (16 conversations x 3 turns, 20,000-token first turns, graphs to 2,048 rows)"
  s7() {  # s7 POOL: s1_chain.sh's lending soak with the soak memory knobs
    CHUNKED_PREFILL=8192 PREFILL_GRAPH_MAX=2048 MAX_TOTAL_TOKENS=$1 TAG=-lend$N EXTRA_ENV="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1" \
      FLAGS="--enable-layernorm-sp --min-free-slots-delay 12 --layernorm-sp-min-tokens 1024 $LEND $SOAK_DEC" \
      tests/run_verify_attn.sh 4 $T -e128h64 16 3 20000 > $L-s7-lendsoak.out 2>&1 || true
  }
  s7 $SOAK_KV
  if oom_in vattn-tp4-e128h64-lend$N ""; then
    echo "CUDA OOM: once more with a $SOAK_KV_RETRY-token pool"
    cp $L-s7-lendsoak.out $L-s7-lendsoak.oom1.out; s7 $SOAK_KV_RETRY
  fi
  st=0; why=$(soak_clean $L-s7-lendsoak.out vattn-tp4-e128h64-lend$N "VATTN done" 48) || st=$?
  mem_report S7-mem logs/vattn-tp4-e128h64-lend$N/server.log 4.6
  if gate S7 $st "$why"; then
    verdict S7 PASS "$why: every request of the lending soak completed"
    lent S7-loans logs/vattn-tp4-e128h64-lend$N/server.log
  fi

  header "S8a validate_tree.sh step 1: TP1 pair against wt-next (greedy tokens must match)"
  TAG=-c$N tests/run_tree_pair.sh 1 -rank32 /work/serving/wt-next $T 300,1300,6000,4x800,20000 96 > $L-s8a-pair.out 2>&1 || true
  st=0; why=$(pair_clean $L-s8a-pair.out pair-tp1-rank32-c$N "a b" "PAIR done") || st=$?
  if gate S8a $st "$why"; then
    tail -n 4 $L-s8a-pair.out | cut -c1-160
    if grep -qx PASS $L-s8a-pair.out && ! grep -qx FAIL $L-s8a-pair.out; then
      verdict S8a PASS "TP1 greedy continuations equal wt-next's for 300 / 1,300 / 6,000 / 4x800 / 20,000-token prompts"
    else verdict S8a FAIL "sp_compare diff did not PASS ($L-s8a-pair.out)"; fi
  fi
  header "S8b validate_tree.sh step 2: TP1 smoke, 6 conversations x 3 turns, 20,000-token first turns"
  TAG=-c$N tests/run_verify_attn.sh 1 $T -rank32 6 3 20000 > $L-s8b-smoke.out 2>&1 || true
  st=0; why=$(soak_clean $L-s8b-smoke.out vattn-tp1-rank32-c$N "VATTN done" 18) || st=$?
  if gate S8b $st "$why"; then verdict S8b PASS "$why"; fi
  header "S8c validate_tree.sh step 4: 4-rank soak, flags off, SP in graphs to 8,192 rows, slot threshold"
  CHUNKED_PREFILL=8192 PREFILL_GRAPH_MAX=8192 MAX_TOTAL_TOKENS=200000 TAG=-c$N \
    FLAGS="--enable-layernorm-sp --min-free-slots-delay 12 --layernorm-sp-min-tokens 1024" \
    tests/run_verify_attn.sh 4 $T -e128h64 16 3 9000 > $L-s8c-soak.out 2>&1 || true
  st=0; why=$(soak_clean $L-s8c-soak.out vattn-tp4-e128h64-c$N "VATTN done" 48) || st=$?
  if gate S8c $st "$why"; then verdict S8c PASS "$why"; fi
  verdict S8-eplb SKIP "validate_tree.sh step 3 (run_eplb.sh): its launch B passes --init-expert-location, which item a refuses (logs/eplb-vW2.out, 20:55 UTC Nov 15); S9 instead"

  if [[ ${RUN_EPLB_SOAK:-1} == 1 ]]; then
    header "S9 rebalancer soak: online swap rebalancing under multi-turn load (8 conversations x 4 turns, threshold 0.999)"
    FLAGS="--enable-layernorm-sp --layernorm-sp-min-tokens 1024 --min-free-slots-delay 12 --eplb-min-rebalancing-utilization-threshold 0.999 --expert-balancedness-report-mode server_log" \
      CHUNK=8192 PGM=2048 TAG=-c$N \
      tests/run_eplb_soak.sh 4 $T -e128-real 8 4 9000 > $L-s9-eplbsoak.out 2>&1 || true
    st=0; why=$(soak_clean $L-s9-eplbsoak.out eplb-soak-tp4-e128-real-c$N "SOAK done" 32) || st=$?
    if gate S9 $st "$why"; then
      reb=$(grep -oE "^rebalances: [0-9]+" $L-s9-eplbsoak.out | grep -oE "[0-9]+$" | tail -1) || true
      grep -E "^rebalances|^tracebacks" $L-s9-eplbsoak.out || true
      if [[ ${reb:-0} -gt 0 ]]; then verdict S9 PASS "$why; $reb rebalance(s) ran under load"
      else verdict S9 FAIL "$why but no rebalance ran (threshold 0.999 must trigger one): the soak did not exercise the wiring"; fi
    fi
  else
    verdict S9 SKIP "RUN_EPLB_SOAK=0"
  fi
}

if [[ ${SKIP_SERVER:-0} == 1 ]]; then verdict S1-S9 SKIP "SKIP_SERVER=1"; else server_steps; fi
./ctl.sh stop > /dev/null 2>&1 || true
summary $N
