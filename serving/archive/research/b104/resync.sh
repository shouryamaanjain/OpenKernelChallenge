#!/usr/bin/env bash
# Bring PL9q11's later changes into wt-pl9x: build base + the start patch (S) and base + the current patch-PL9q11.diff
# (F) under /tmp, and for every file that differs between S and F copy F's file into wt-pl9x when wt-pl9x's file is
# still S's (a file PL9q12 also changed is reported as a conflict, not touched). Also leaves F as /tmp/b104-q11f for
# identity_check_q12.py.
#   resync.sh [PATCH]      (default /home/ubuntu/okc-work/serving/patch-PL9q11.diff)
set -euo pipefail
S=/home/ubuntu/okc-work/serving; P=${1:-$S/patch-PL9q11.diff}
cp $P /tmp/b104-q11f.diff
echo "PL9q11 now: $(stat -c %s /tmp/b104-q11f.diff) B sha256 $(sha256sum /tmp/b104-q11f.diff | cut -c1-16) (start: $(sha256sum $S/research/b104/patch-PL9q11.start.diff | cut -c1-16))"
for t in s f; do
  d=/tmp/b104-q11$t; rm -rf $d; mkdir -p $d
  git -C $S/sglang archive 297e54fd python/sglang | tar -x -C $d
  (cd $d && git apply $( [[ $t == s ]] && echo $S/research/b104/patch-PL9q11.start.diff || echo /tmp/b104-q11f.diff ))
done
cd /tmp/b104-q11s
diff -rq python/sglang /tmp/b104-q11f/python/sglang | grep '^Only in' | sed 's/^/CONFLICT (file set changed): /' || true
changed=$(diff -rq python/sglang /tmp/b104-q11f/python/sglang | awk '/^Files/ {print $2}' || true)
[[ -z $changed ]] && { echo "no changed file since the start patch"; exit 0; }
for f in $changed; do
  if cmp -s $f $S/wt-pl9x/$f; then
    cp /tmp/b104-q11f/$f $S/wt-pl9x/$f; echo "synced $f"
  else
    echo "CONFLICT (also changed in wt-pl9x): $f"
  fi
done
