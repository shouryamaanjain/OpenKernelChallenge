#!/usr/bin/env bash
# Assemble patch-H = wt-place (patch-G + static expert placement for Muse) + a placement JSON, and check it
# against the patch rules.   build_patch_h.sh PLACEMENT_JSON
set -euo pipefail
JSON=$(realpath "$1")
SERVING=/home/ubuntu/okc-work/serving
WT=$SERVING/wt-place
DST=python/sglang/srt/eplb/placements/muse_spark_open_ep8.json
python3 - "$JSON" <<'PY'
import json, sys
rows = json.load(open(sys.argv[1]))["physical_to_logical_map"]
assert len(rows) == 62 and all(sorted(r) == list(range(256)) for r in rows), "not 62 permutations of 256"
print("placement: 62 layers x 256 experts, every row a permutation;", sum(r != list(range(256)) for r in rows), "rows differ from the trivial order")
PY
mkdir -p $WT/$(dirname $DST)
cp "$JSON" $WT/$DST
cd $WT
uvx ruff@0.15.1 format python/sglang/srt/models/muse_spark.py python/sglang/srt/models/muse_spark_omni.py | tail -1
uvx isort@7.0.0 python/sglang/srt/models/muse_spark.py python/sglang/srt/models/muse_spark_omni.py
uvx ruff@0.15.1 check python/sglang/srt/models/muse_spark.py python/sglang/srt/models/muse_spark_omni.py | tail -1
git add -A python/sglang
git diff --cached 297e54fd -- python/sglang > $SERVING/patch-H.diff
cd $SERVING
ls -l patch-H.diff
echo "sha256 prefix: $(sha256sum patch-H.diff | cut -c1-16)"
echo "added lines over 400 chars: $(awk 'length($0) > 400 && /^\+/' patch-H.diff | wc -l)"
echo "forbidden words: $(grep -c 'KC_RESULT\|KC_SERVING\|/kc-root\|result_secret\|serviceaccount' patch-H.diff || true)"
echo "files: $(grep -c '^diff --git' patch-H.diff)"
rm -rf /tmp/chkH && git -C $SERVING/sglang worktree add --detach /tmp/chkH 297e54fd > /dev/null 2>&1
(cd /tmp/chkH && git apply --check $SERVING/patch-H.diff && git apply $SERVING/patch-H.diff && echo "applies cleanly to 297e54fd" &&
  diff -r -q python/sglang $WT/python/sglang -x __pycache__ -x '*.so' -x '*.pyc' | head -3; echo "(no lines above = tree identical to wt-place)")
git -C $SERVING/sglang worktree remove --force /tmp/chkH
