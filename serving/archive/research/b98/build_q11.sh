#!/usr/bin/env bash
# Rebuild wt-pl9w's PL9q11 content from wt-pl9v (= PL9q9 + 6b): restore every file the two trim scripts or change 2
# touch, apply the 6b fix (six_b_fix.py), change 2 (comment line $1), the doc trims and the kernel comment trims, check, and write the patch $2.
set -euo pipefail
S=/home/ubuntu/okc-work/serving; cd $S
LINE=${1:?second comment line}; OUT=${2:-/tmp/pl9w.diff}
files=$(python3 - <<'PY'
import importlib.util
fs = set()
for f in ("research/b98/trim_docs_q11.py", "research/b98/trim_cuh_q11.py"):
    s = importlib.util.spec_from_file_location("t", f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    fs |= {t[0] for t in m.TRIMS}
fs.add("python/sglang/srt/models/muse_spark.py"); fs.add("python/sglang/srt/models/dflash.py"); fs.add("python/sglang/srt/layers/layernorm_sp.py"); fs.add("python/sglang/srt/arg_groups/fields/parallel.py")
print(" ".join(sorted(fs)))
PY
)
for f in $files; do cp wt-pl9v/$f wt-pl9w/$f; done
python3 research/b98/six_b_fix.py wt-pl9w
python3 research/b98/change2.py wt-pl9w "$LINE"
# BOUND_KIB / BOUND_LINE: change 3 (the pass bound), once the replays have chosen it.
if [[ -n ${BOUND_KIB:-} ]]; then python3 research/b98/change3.py wt-pl9w $BOUND_KIB "$BOUND_LINE"; fi
# GATHER_CAP=1: PL9q11c, the drafter fc gatherer capped at 8,192 rows (gather_cap.py), after the doc trims below.
python3 research/b98/trim_docs_q11.py wt-pl9w
python3 research/b98/trim_cuh_q11.py wt-pl9w
if [[ ${GATHER_CAP:-0} == 1 ]]; then python3 research/b98/gather_cap.py wt-pl9w; fi
# Q11D=1: PL9q11d, the audit L5 / L6 edits of dflash.py (q11d_edits.py), after the gather cap.
if [[ ${Q11D:-0} == 1 ]]; then python3 research/b98/q11d_edits.py wt-pl9w; fi
# Q11E=1: PL9q11e, the lend-experts help text states the 4,096-row by-expert threshold (q11e_edit.py).
if [[ ${Q11E:-0} == 1 ]]; then python3 research/b98/q11e_edit.py wt-pl9w; fi
rig/build_patch.sh wt-pl9w $OUT
