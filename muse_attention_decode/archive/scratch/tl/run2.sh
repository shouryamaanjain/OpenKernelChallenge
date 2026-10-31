#!/bin/bash
cd /work/muse_attention_decode
N=$(cat scratch/tl/names_d1f20.json)
for f in "$@"; do echo "== $f"; python3 /tmp/tl_clkrun20.py $f 1 "$N" 2>&1 | grep -v Warn | tail -8; done
