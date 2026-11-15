#!/usr/bin/env bash
# Shared helpers of chain_V5.sh and chain_W3.sh (sourced by them; not runnable on its own). README.md has the steps,
# what each proves, and the memory arithmetic behind the knobs.
#
# Rig conventions, as in rig/tests/*.sh:
# - host /home/ubuntu/okc-work = container /work; servers and kernel tests run in okc-serve;
# - every GPU user takes /work/.gpu.lock itself: launch.sh holds it for the server's lifetime, the kernel tests take
#   it through bench/moe_bench.hold_gpu_lock(). So the chain holds no lock of its own (a chain-wide flock would
#   deadlock against launch.sh's), and another session can run between two steps; ctl.sh stop, which every runner
#   calls first, kills ANY sglang server in okc-serve;
# - the runners (tests/run_*.sh) count tracebacks BEFORE they stop the server: the 2 tracebacks every stopped
#   server leaves in its log are the shutdown, not a finding.
# Verdicts: PASS, FAIL, RIG-OOM (CUDA OOM on the shared 80 GB GPU: a rig limit, inconclusive), SKIP, INFO.

RIG=/home/ubuntu/okc-work/serving/rig
S=/work/serving
D=/work/serving/rig/hid            # dumps, container path
HD=$RIG/hid                        # dumps, host path
TESTS=/work/serving/rig/tests

to_container() { case $1 in /home/ubuntu/okc-work/*) echo "/work/${1#/home/ubuntu/okc-work/}" ;; *) echo "$1" ;; esac; }
to_host() { case $1 in /work/*) echo "/home/ubuntu/okc-work/${1#/work/}" ;; *) echo "$1" ;; esac; }

RESULTS=()
verdict() {  # verdict STEP PASS|FAIL|RIG-OOM|SKIP|INFO TEXT
  RESULTS+=("$1|$2|$3")
  printf '>>> %-16s %-7s %s\n' "$1" "$2" "$3"
}
header() { echo; echo "##### $* $(date -u +%T)"; }
count() {  # count ERE FILE: matching lines (0 if none or no file)
  local n
  n=$(grep -cE -- "$1" "$2" 2>/dev/null) || true
  echo "${n:-0}"
}
need() {  # need STEP DIR...: host dirs that a step compares against; FAIL (and status 1) if one is missing or empty
  local id=$1 d; shift
  for d in "$@"; do
    if [[ -z $(ls -A "$d" 2>/dev/null) ]]; then verdict "$id" FAIL "reference dumps missing: $d"; return 1; fi
  done
}

# ---- kernel level ---------------------------------------------------------------------------------------------
ktest() {  # ktest LOG TIMEOUT_S SCRIPT ARGS...: a single-GPU rig test on tree $T (cd /tmp keeps the cwd's sglang/ off
           # sys.path, as in every rig test); the exit status goes into the log, never into the chain
  local log=$1 t=$2; shift 2
  echo "# $(date -u +%T) PYTHONPATH=$T/python python $*" > "$log"
  docker exec okc-serve bash -c "cd /tmp && PYTHONPATH=$T/python timeout $t python $*" >> "$log" 2>&1 \
    || echo "exit status $?" >> "$log"
}
memcheck() {  # memcheck LOG TIMEOUT_S SCRIPT ARGS...: the same under compute-sanitizer memcheck (validate_tree.sh's command)
  local log=$1 t=$2; shift 2
  echo "# $(date -u +%T) PYTHONPATH=$T/python compute-sanitizer --tool memcheck python $*" > "$log"
  docker exec okc-serve bash -c "cd /tmp && PYTHONPATH=$T/python timeout $t compute-sanitizer --tool memcheck python $*" \
    >> "$log" 2>&1 || echo "exit status $?" >> "$log"
}
sanitizer_ok() {  # sanitizer_ok LOG: no invalid access, and every error memcheck counted is the cuGetProcAddress noise
                  # (20 of them in N1 / R1 / S2 / U1 / V4 and wt-j: RESEARCH_LOG Nov 15 18:10, logs/rr2-checks.out)
  local log=$1 bad hits proc summ
  bad=$(count "Invalid (__global__|__shared__|__local__|global|shared|local)|out of bounds|[Mm]isaligned|Race reported|ILLEGAL_ADDRESS|IllegalAddress|unspecified launch failure" "$log")
  hits=$(count "Program hit" "$log")
  proc=$(count "Program hit.*cuGetProcAddress" "$log")
  summ=$(grep -oE "ERROR SUMMARY: [0-9]+" "$log" | grep -oE "[0-9]+$" | tail -1) || true
  echo "invalid / out-of-bounds lines $bad, API errors $hits (cuGetProcAddress $proc), ERROR SUMMARY ${summ:-missing}"
  [[ $bad == 0 && $hits == "$proc" && ${summ:-x} == "$proc" ]]
}

kernel_steps() {  # K1..K10 on tree $T; logs $L-k*.out
  local log ncase res nok nstray w why
  header "K1 expert op vs snap-V4's dump (tests/experts_tree_compare.py check, rig/hid/rr2)"
  # rig/hid/rr2: 29 cases dumped with snap-V4 at 18:04 UTC Nov 15 (logs/rr2-dump.out; RESEARCH_LOG Nov 15 18:10-18:30).
  # CHECK: no command line was logged for the dump; "dump with snap-V4, check with wt-j" is from the research log.
  log=$L-k1-experts-compare.out
  if need K1 "$HD/rr2"; then
    ncase=$(ls "$HD"/rr2/case*.pt | wc -l)
    ktest "$log" 3600 $TESTS/experts_tree_compare.py check $D/rr2
    res=$(grep -oE "RESULT: [0-9]+ cases, [0-9]+ failed" "$log" | tail -1) || true
    nok=$(count "\| ok$" "$log")
    nstray=$(grep -oE "differing rows outside them [0-9]+" "$log" | grep -vcE " 0$") || true
    tail -n 3 "$log" | cut -c1-220
    if [[ $res == "RESULT: $ncase cases, 0 failed" && $nok == "$ncase" && ${nstray:-0} == 0 ]]; then
      verdict K1 PASS "$ncase / $ncase cases ok; differing rows outside path-changed experts: 0 in every case"
    else
      verdict K1 FAIL "${res:-no RESULT line}; ok lines $nok of $ncase; cases with stray differing rows ${nstray:-?} ($log)"
    fi
  fi

  header "K2 route-row layout vs numpy, scratch restored (tests/route_table_check.py)"
  log=$L-k2-route-table.out
  ktest "$log" 1800 $TESTS/route_table_check.py
  grep -E "not restored|and after an odd|RESULT" "$log" | cut -c1-200 || true
  if grep -q "^RESULT: PASS" "$log"; then verdict K2 PASS "every table field equals numpy; scratch rows all sentinel after both clean-up sequences"
  else verdict K2 FAIL "no 'RESULT: PASS' ($log)"; fi

  header "K3 lending route kernels vs torch (tests/lending_ops_check.py)"
  log=$L-k3-lending-ops.out
  ktest "$log" 1800 $TESTS/lending_ops_check.py
  res=$(grep -oE "RESULT: [0-9]+ comparisons, [0-9]+ failures" "$log" | tail -1) || true
  echo "${res:-no RESULT line}"
  if [[ $res =~ ^RESULT:\ [1-9][0-9]*\ comparisons,\ 0\ failures$ ]]; then verdict K3 PASS "$res (2,192 / 0 on V3 / V4 / wt-j)"
  else verdict K3 FAIL "${res:-no RESULT line} ($log)"; fi

  # lending_values_check.py: DISTINCT tables and per-expert scales (down to 1/256) on every simulated rank; the sum over
  # ranks with lending must equal the sum without it up to bf16 rounding of the partial sums (script threshold 0.02)
  for w in "K4 4 ranks, 8,192 tokens, every loan allowed|k4-values|" \
           "K5 4 ranks, 16,384 tokens (several route-row launches per call)|k5-values16k|--tokens 16384" \
           "K6 8 ranks, recorded routing, the tree's plan constants|k6-values-rec8|--ranks 8 --routes /work/serving/rig/real/analysis/routes_prompt_night1.npy --keep-plan"; do
    IFS='|' read -r name slug args <<< "$w"
    header "${name%% *} lending values: ${name#* }"
    log=$L-$slug.out
    # CHECK: K6 repeats "the tree's plan on recorded routing at 8 ranks" (RESEARCH_LOG Nov 15 15:05); the exact
    # command was not logged, these are the script's own flags for it
    ktest "$log" 1800 $TESTS/lending_values_check.py $args
    res=$(grep -oE "RESULT: worst per-row error [0-9.e+-]+ \([a-zA-Z ]+\)" "$log" | tail -1) || true
    nloan=$(grep -E "^pass [0-9]+: loans \[\(" "$log" | wc -l) || true
    echo "${res:-no RESULT line}; passes with loans: $nloan"
    if [[ $res == *"(rounding only)" && $nloan -gt 0 ]]; then verdict "${name%% *}" PASS "$res, $nloan passes with loans (2.9e-3 on wt-j)"
    else verdict "${name%% *}" FAIL "${res:-no RESULT line}, passes with loans $nloan ($log)"; fi
  done

  header "K7 lending values, NEGATIVE CONTROL --break-scale (borrowers read the scale one expert off): must be WRONG"
  log=$L-k7-values-breakscale.out
  ktest "$log" 1800 $TESTS/lending_values_check.py --break-scale
  res=$(grep -oE "RESULT: worst per-row error [0-9.e+-]+ \([a-zA-Z ]+\)" "$log" | tail -1) || true
  echo "${res:-no RESULT line}"
  if [[ $res == *"(WRONG VALUES)" ]]; then verdict K7 PASS "control fails as it must: $res (0.44 on wt-j)"
  else verdict K7 FAIL "control did not fail: ${res:-no RESULT line} -> K4-K6 cannot see a wrong scale ($log)"; fi

  header "K8 memcheck, expert kernel on every pass geometry (tests/experts_sanitize_cases.py, validate_tree.sh's step)"
  log=$L-k8-memcheck.out
  memcheck "$log" 7200 $TESTS/experts_sanitize_cases.py
  why=$(sanitizer_ok "$log") && st=0 || st=$?
  echo "$why; finite True $(count 'finite True' "$log"), finite False $(count 'finite False' "$log")"
  if [[ $st == 0 ]] && grep -q "^RESULT: OK" "$log"; then verdict K8 PASS "RESULT: OK; $why"
  else verdict K8 FAIL "$why; RESULT line: $(grep -h '^RESULT' "$log" || echo none) ($log)"; fi

  if [[ ${MEMCHECK_EXTRA:-1} == 1 ]]; then
    header "K9 memcheck, route-row layout incl. 16,384 / 20,000-token calls (tests/route_table_check.py)"
    log=$L-k9-memcheck-routes.out
    memcheck "$log" 7200 $TESTS/route_table_check.py
    why=$(sanitizer_ok "$log") && st=0 || st=$?
    echo "$why"
    if [[ $st == 0 ]] && grep -q "^RESULT: PASS" "$log"; then verdict K9 PASS "RESULT: PASS under memcheck; $why"
    else verdict K9 FAIL "$why; RESULT line: $(grep -h '^RESULT' "$log" || echo none) ($log)"; fi

    header "K10 memcheck, lending route kernels (tests/lending_ops_check.py; research/b53/lending_v2_spec.md: missing so far)"
    log=$L-k10-memcheck-lending.out
    memcheck "$log" 7200 $TESTS/lending_ops_check.py
    why=$(sanitizer_ok "$log") && st=0 || st=$?
    res=$(grep -oE "RESULT: [0-9]+ comparisons, [0-9]+ failures" "$log" | tail -1) || true
    echo "$why; ${res:-no RESULT line}"
    if [[ $st == 0 && $res =~ \ 0\ failures$ ]]; then verdict K10 PASS "$res under memcheck; $why"
    else verdict K10 FAIL "$why; ${res:-no RESULT line} ($log)"; fi
  else
    verdict K9-K10 SKIP "MEMCHECK_EXTRA=0"
  fi
}

# ---- static checks (CPU only) -----------------------------------------------------------------------------------
tree_markers() {  # tree_markers STEP V5|W3: the tree at $TH is the intended stack
  local id=$1 mode=$2 errs=() info
  local k=$TH/python/sglang/kernels/ops/moe/muse_spark_nvfp4_experts.py f=$TH/python/sglang/srt/arg_groups/fields/parallel.py
  local m=$TH/python/sglang/srt/models/muse_spark.py e=$TH/python/sglang/srt/arg_groups/fields/exec_.py
  local swap=$TH/python/sglang/srt/eplb/eplb_algorithms/swap.py
  info=$(grep -hE "^_MAX_ROWS_PER_LAUNCH = " "$k" 2>/dev/null) || true
  # CHECK: 20480 is wt-j's value at 21:43 UTC (Batch 65 freeze); research/b63/checks.md mentions 16,384 as an option (README memory)
  if [[ $info != "_MAX_ROWS_PER_LAUNCH = 20480" ]]; then errs+=("route-row launch size is '${info:-missing}', not 20480 (one-launch layout)"); fi
  if ! grep -q "layernorm_sp_lend_experts:" "$f"; then errs+=("no --layernorm-sp-lend-experts field"); fi
  if ! grep -q "class MuseSpark1xLogitsProcessor" "$m"; then errs+=("no MuseSpark1xLogitsProcessor: the shim's aux dump hooks it"); fi
  if [[ $mode == V5 ]]; then
    if grep -q "layernorm_sp_replicate_o_proj:" "$f"; then errs+=("has the replicated o_proj: not a V5 tree"); fi
    if [[ ! -f $swap ]]; then errs+=("eplb_algorithms/swap.py missing: rebalancer removed (item b), not a V5 tree"); fi
    if ! grep -q "does not support --init-expert-location" "$m"; then errs+=("static placement still present: diet item a not applied"); fi
  else
    if ! grep -q "layernorm_sp_replicate_o_proj:" "$f"; then errs+=("no --layernorm-sp-replicate-o-proj field (W2 part missing)"); fi
    if [[ -f $swap ]]; then errs+=("eplb_algorithms/swap.py present: diet item b not applied"); fi
    if grep -q "expert_distribution_recorder_min_tokens" "$e"; then errs+=("--expert-distribution-recorder-min-tokens present: item b not applied"); fi
  fi
  if (( ${#errs[@]} == 0 )); then verdict "$id" PASS "$mode markers: one-launch layout ($info), lending$( [[ $mode == W3 ]] && echo ', replicated o_proj, no rebalancer (item b)' || echo ', no replicated o_proj, rebalancer kept, item a')"
  else verdict "$id" FAIL "$(IFS=';'; echo "${errs[*]}")"; fi
}

shim_anchors() {  # shim_anchors STEP ENV...: every source edit the rig shim will make under these switches finds its
                  # anchor in the tree (the shim raises at import otherwise, i.e. a launch failure); imports
                  # rig/shim/sitecustomize.py in a host python only to read its edit tables
  local id=$1 out st=0; shift
  out=$(env "$@" python3 -I -c "$(_shim_tables_py)" "$TH" "$RIG/shim/sitecustomize.py" 2>&1) || st=$?
  echo "$out" | cut -c1-200
  if [[ $st == 0 ]]; then verdict "$id" PASS "rig shim anchors all present ($(echo "$out" | head -1))"
  else verdict "$id" FAIL "rig shim anchors missing: the launches using them will fail at import ($(echo "$out" | tr '\n' ' ' | cut -c1-240))"; fi
}
_shim_tables_py() {
  cat <<'PY'
import importlib.util, os, sys
tree, shim = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("rig_shim_tables", shim)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sys.meta_path[:] = [f for f in sys.meta_path if type(f).__name__ != "_Finder"]
missing = []
for name, edits in mod._SOURCE_PATCHES.items():
    path = os.path.join(tree, "python", *name.split(".")) + ".py"
    src = open(path).read() if os.path.exists(path) else ""
    for edit in edits:
        choices = edit if isinstance(edit, list) else [edit]
        if sum(src.count(old) == 1 for old, _ in choices) != 1:
            missing.append(f"{name}: {choices[0][0].strip()[:70]!r}")
print(f"{sum(len(e) for e in mod._SOURCE_PATCHES.values())} edits in {len(mod._SOURCE_PATCHES)} modules, missing anchors: {len(missing)}")
for m in missing:
    print("  " + m)
sys.exit(1 if missing else 0)
PY
}

flagset_check() {  # flagset_check STEP V5|W3: static check of $FLAGSET, the FULL flag list the judge run will get, as
                   # "--flag k=v" pairs (the judge's flag form) or plain "--k v"
  local id=$1 mode=$2 tok prev="" name toks=() names=() bad=() miss=() unknown=() memf="" memf_next=0
  if [[ -z ${FLAGSET:-} ]]; then
    verdict "$id" FAIL "FLAGSET is empty: export the full flag list of the planned judge run (README)"; return 0
  fi
  read -ra toks <<< "$FLAGSET"
  for tok in "${toks[@]}"; do
    name=""
    if [[ $memf_next == 1 ]]; then memf=$tok; memf_next=0
    elif [[ $prev == --flag ]]; then name=${tok#--}
    elif [[ $tok == --* && $tok != --flag ]]; then name=${tok#--}; fi
    prev=$tok
    if [[ -n $name ]]; then
      if [[ ${name%%=*} == mem-fraction-static || ${name%%=*} == mem_fraction_static ]]; then
        if [[ $name == *=* ]]; then memf=${name#*=}; else memf_next=1; fi
      fi
      name=${name%%=*}; names+=("${name//_/-}")
    fi
  done
  for name in "${names[@]}"; do
    # the rebalancer's flag family (item b removes its wiring: --enable-eplb / the recorder / the balancedness report
    # assert at startup, --expert-distribution-recorder-min-tokens is gone from argparse, --eplb-algorithm swap and
    # --init-expert-location / --ep-num-redundant-experts are silent no-ops) and what lending refuses at startup
    # CHECK: ep-dispatch-algorithm is in the family by reading (it needs expert-location metadata), not by a test
    if [[ $name =~ ^(enable-eplb|eplb-.*|expert-distribution-recorder-.*|enable-expert-distribution-metrics|expert-balancedness-report-mode|init-expert-location|ep-num-redundant-experts|ep-dispatch-algorithm|enable-deterministic-inference|cpu-offload-gb|enable-memory-saver)$ ]]; then
      bad+=("$name")
    fi
    if [[ $mode == V5 && $name == layernorm-sp-replicate-o-proj ]]; then bad+=("$name (V5 has no replicated o_proj: argparse rejects it)"); fi
    if ! grep -rqE "^\s+${name//-/_}:" "$TH"/python/sglang/srt/arg_groups/fields/ 2>/dev/null; then unknown+=("$name"); fi
  done
  local required="enable-layernorm-sp layernorm-sp-lend-experts"
  if [[ $mode == W3 ]]; then required+=" layernorm-sp-replicate-o-proj"; fi
  for need_flag in $required; do
    if ! printf '%s\n' "${names[@]}" | grep -qx -- "$need_flag"; then miss+=("$need_flag"); fi
  done
  echo "flags: ${names[*]}"
  if (( ${#unknown[@]} )); then verdict "$id-names" INFO "not a field of the tree (argparse would reject them, unless they are not sglang flags): ${unknown[*]}"; fi
  verdict "$id-memfrac" INFO "mem-fraction-static ${memf:-not set}: the layout adds 0.63 GB per GPU before KV sizing (research/b63/checks.md: +0.005)"
  if (( ${#bad[@]} == 0 && ${#miss[@]} == 0 )); then verdict "$id" PASS "no rebalancer flag, nothing lending refuses; present: enable-layernorm-sp, layernorm-sp-lend-experts$( [[ $mode == W3 ]] && echo ', layernorm-sp-replicate-o-proj')"
  else verdict "$id" FAIL "forbidden: ${bad[*]:-none}; missing: ${miss[*]:-none}"; fi
}

# ---- server level ---------------------------------------------------------------------------------------------
oom_in() {  # oom_in RUNDIR KIND...: a CUDA OOM in those servers' logs (the 207,618,048-byte "memory allocation
            # failed" warnings of the DFLASH sampling rehearsal at startup are benign and do not match)
  local dir=$RIG/logs/$1 k; shift
  for k in "$@"; do
    if grep -qE "OutOfMemoryError|CUDA out of memory" "$dir/server${k:+-$k}.log" 2>/dev/null; then return 0; fi
  done
  return 1
}
pair_clean() {  # pair_clean LOG RUNDIR "KINDS" DONE_WORD: every kind launched, recorded with 0 tracebacks before the stop,
                # the runner finished, no CUDA OOM. Prints why not; status 0 clean, 1 failed, 2 CUDA OOM
  local log=$1 dir=$2 kinds=$3 done_word=$4 k tb
  for k in $kinds; do
    if oom_in "$dir" "$k"; then
      echo "CUDA OOM in logs/$dir/server-$k.log: $(grep -ohE 'Tried to allocate [0-9.]+ [GM]iB\. GPU 0 has a total capacity of [0-9.]+ GiB of which [0-9.]+ [GM]iB is free' "$RIG/logs/$dir/server-$k.log" | head -1)"
      return 2
    fi
  done
  if grep -qE "launch [ab] failed" "$log" 2>/dev/null; then echo "launch failed: $(grep -A5 -E 'launch [ab] failed' "$log" | tr '\n' ' ' | cut -c1-300)"; return 1; fi
  for k in $kinds; do
    tb=$(grep -oE "^$k \(.*\): tracebacks [0-9]+" "$log" 2>/dev/null | grep -oE "[0-9]+$" | tail -1) || true
    if [[ $tb != 0 ]]; then echo "$k: tracebacks ${tb:-line missing} ($log)"; return 1; fi
  done
  if ! grep -q "$done_word" "$log" 2>/dev/null; then echo "runner did not finish ($log)"; return 1; fi
  echo "clean"
}
soak_clean() {  # soak_clean LOG RUNDIR DONE_WORD REQUESTS: as pair_clean for tests/run_verify_attn.sh / run_eplb_soak.sh
  local log=$1 dir=$2 done_word=$3 want=$4 ok tb
  if oom_in "$dir" ""; then echo "CUDA OOM in logs/$dir/server.log"; return 2; fi
  if grep -q "launch failed" "$log" 2>/dev/null; then echo "launch failed: $(grep -A5 'launch failed' "$log" | tr '\n' ' ' | cut -c1-300)"; return 1; fi
  ok=$(grep -ohE "requests ok=[0-9]+ failed=[0-9]+" "$RIG/logs/$dir/load.out" 2>/dev/null | tail -1) || true
  tb=$(grep -oE "^tracebacks: [0-9]+" "$log" 2>/dev/null | grep -oE "[0-9]+$" | tail -1) || true
  if [[ $ok != "requests ok=$want failed=0" ]]; then echo "${ok:-no requests line}, expected requests ok=$want failed=0"; return 1; fi
  if [[ $tb != 0 ]]; then echo "tracebacks ${tb:-line missing}"; return 1; fi
  if ! grep -q "$done_word" "$log" 2>/dev/null; then echo "runner did not finish"; return 1; fi
  echo "$ok, tracebacks 0"
}
gate() {  # gate STEP STATUS WHY: verdict for an unclean run; status 0 only for a clean one
  case $2 in
    0) return 0 ;;
    2) verdict "$1" RIG-OOM "$3 (rig memory, not a code finding: README, memory)"; return 1 ;;
    *) verdict "$1" FAIL "$3"; return 1 ;;
  esac
}
checker() {  # checker STEP RULE LOG CMD...: a checker whose exit status is its verdict (0 = PASS); output appended to LOG
  local id=$1 rule=$2 log=$3 st=0; shift 3
  echo "# $(date -u +%T) $*" >> "$log"
  "$@" > "$log.tmp" 2>&1 || st=$?
  cat "$log.tmp" >> "$log"; tail -n 6 "$log.tmp" | cut -c1-200; rm -f "$log.tmp"
  if [[ $st == 0 ]]; then verdict "$id" PASS "$rule"; else verdict "$id" FAIL "$rule [exit $st, $log]"; fi
}
lent() {  # lent STEP SERVER_LOG: forced lending made loans (else every slice check passes vacuously)
  local n
  n=$(grep -oE "rig: expert lending \{[^}]*\}" "$2" 2>/dev/null | grep -oE "'loans': [0-9]+" | grep -oE "[0-9]+$" | sort -n | tail -1) || true
  if [[ ${n:-0} -gt 0 ]]; then verdict "$1" PASS "loans made ($n by the last logged stage count; logged at stages 1, 10, 100, ...)"
  else verdict "$1" FAIL "no loan logged in $2: the lending comparisons would pass vacuously"; fi
}
exchanged() {  # exchanged STEP SERVER_LOG: the replicated o_proj path ran
  local n
  n=$(grep -oE "rig: replicated o_proj exchanges [0-9]+" "$2" 2>/dev/null | grep -oE "[0-9]+$" | sort -n | tail -1) || true
  if [[ ${n:-0} -gt 0 ]]; then verdict "$1" PASS "replicated o_proj exchanges ran ($n by the last log line)"
  else verdict "$1" FAIL "no 'rig: replicated o_proj exchanges' line in $2: the o_proj comparison would be vacuous"; fi
}
mem_report() {  # mem_report STEP SERVER_LOG TARGET_GIB: free GPU memory when the server was ready (GPU-wide, all ranks)
  local m
  m=$(grep -oE "available_gpu_mem=[0-9.]+" "$2" 2>/dev/null | head -1 | cut -d= -f2) || true
  if [[ -z $m ]]; then verdict "$1" INFO "no available_gpu_mem line in $2"; return 0; fi
  if awk -v m="$m" -v t="$3" 'BEGIN { exit !(m >= t) }'; then verdict "$1" INFO "free at ready $m GiB (README target >= $3)"
  else verdict "$1" INFO "free at ready $m GiB, BELOW the README target $3: an OOM in this step is the rig's limit"; fi
}
dumps_close() {  # dumps_close A_DIR B_DIR TOL MIN_ROWS (container paths): hidden_diff.py's rule (relative L2 < TOL over the
                 # whole dump and per quarter of its rows) on every hs / aux dump of >= MIN_ROWS rows present in both with
                 # the same shape, so a short tail pass that ran in a graph in one launch and eagerly in the other is
                 # left out; exit 0 = PASS
  docker exec -i okc-serve python3 - "$@" <<'PY'
import glob, os, sys, torch
a_dir, b_dir, tol, min_rows = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
seen, ok = 0, True
for pa in sorted(glob.glob(os.path.join(a_dir, "*.pt"))):
    pb = os.path.join(b_dir, os.path.basename(pa))
    if not os.path.exists(pb):
        continue
    a, b = torch.load(pa).double(), torch.load(pb).double()
    if a.shape != b.shape or a.shape[0] < min_rows:
        continue
    seen += 1
    rel = float((a - b).norm() / b.norm().clamp(min=1e-30))
    part = max(float((x - y).norm() / y.norm().clamp(min=1e-30)) for x, y in zip(a.tensor_split(4), b.tensor_split(4)))
    good = bool(torch.isfinite(b).all()) and rel < tol and part < tol
    ok &= good
    print(f"{os.path.basename(pa)} rows {a.shape[0]}: rel L2 {rel:.2e}, worst quarter {part:.2e} {'ok' if good else 'FAIL'}")
print(("PASS" if ok and seen else "FAIL") + f" ({seen} dumps of >= {min_rows} rows)")
sys.exit(0 if ok and seen else 1)
PY
}

summary() {  # summary NAME: every verdict; OVERALL PASS only with no FAIL and no RIG-OOM; marker logs/chain-NAME.done
  local r id v t nfail=0 noom=0 npass=0
  echo; echo "===== chain $1 summary $(date -u +%T) (tree $T)"
  for r in "${RESULTS[@]}"; do
    IFS='|' read -r id v t <<< "$r"
    printf '%-16s %-7s %s\n' "$id" "$v" "$t"
    if [[ $v == FAIL ]]; then nfail=$((nfail + 1)); fi
    if [[ $v == RIG-OOM ]]; then noom=$((noom + 1)); fi
    if [[ $v == PASS ]]; then npass=$((npass + 1)); fi
  done
  if (( nfail == 0 && noom == 0 )); then r="OVERALL: PASS ($npass checks)"
  elif (( nfail == 0 )); then r="OVERALL: INCONCLUSIVE ($noom step(s) hit the rig's memory, $npass checks passed)"
  else r="OVERALL: FAIL ($nfail failed, $noom rig OOM, $npass passed)"; fi
  echo "$r"
  echo "CHAIN $1 done $(date -u +%T): $r" > "$RIG/logs/chain-$1.done"
}
