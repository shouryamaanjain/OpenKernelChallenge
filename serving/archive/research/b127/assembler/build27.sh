#!/usr/bin/env bash
# Assemble tree-cand27 = tree-cand26 + Astra's U8 dflash.py + the one-line `best` allocation change in the worker,
# then build patch-PL9q27.diff with mkpatch.sh (proven byte-identical on q25 / q26) and run verify27.py.
set -euo pipefail
S=/home/ubuntu/okc-work/serving; A=$S/research/b127/assembler
SRC=$S/research/b119/tree-cand26; ASTRA=$S/wt-astra-dp; C=$A/tree-cand27
K=python/sglang/kernels/ops/speculative/dflash.py; WK=python/sglang/srt/speculative/dflash_worker_v2.py
echo "=== build27 $(date -u +%T)"
if [[ -e $C ]]; then docker exec okc-serve rm -rf /work/serving/research/b127/assembler/tree-cand27; rm -rf $C; fi
rsync -a --exclude __pycache__ $SRC/ $C/            # = cp -a minus __pycache__
cp $ASTRA/$K $C/$K                                  # (a) Astra's kernel file
python3 - "$C/$WK" <<'EOF'                          # (b) only the allocation of `best`
import sys
p = sys.argv[1]
s = open(p).read()
old = "self.lookup_best = self.history.new_full((rows,), -1)"
new = "self.lookup_best = self.history.new_full((2, rows), -1)"
assert s.count(old) == 1 and s.count(new) == 0, (s.count(old), s.count(new))
open(p, "w").write(s.replace(old, new))
print("worker: (rows,) -> (2, rows) applied")
EOF
echo "--- Astra's worker v tree-cand26's worker (expect the one line):"
diff $SRC/$WK $ASTRA/$WK > $A/astra_worker_vs_cand26.diff || true; cat $A/astra_worker_vs_cand26.diff
if cmp -s $C/$WK $ASTRA/$WK; then echo "tree-cand27 worker == wt-astra-dp worker (no other differences)";
else echo "*** wt-astra-dp's worker differs from tree-cand27's in more than the one line (NOT taken):"; diff $C/$WK $ASTRA/$WK || true; fi
cmp $C/$K $ASTRA/$K && echo "dflash.py == wt-astra-dp's"
echo "dflash.py bytes: $(stat -c %s $SRC/$K) -> $(stat -c %s $C/$K) ($(( $(stat -c %s $C/$K) - $(stat -c %s $SRC/$K) )) B)"
rm -f $A/patch-PL9q27.diff
$A/mkpatch.sh $C $A/patch-PL9q27.diff
chmod a-w $A/patch-PL9q27.diff
python3 $A/verify27.py
