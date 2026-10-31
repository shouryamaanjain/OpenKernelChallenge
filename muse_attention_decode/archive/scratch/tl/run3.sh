#!/bin/bash
cd /work/muse_attention_decode
N=$(cat $1); shift; CASE=$1; shift; FL=$1; shift
for f in "$@"; do echo "== $f case $CASE flush $FL"; python3 scratch/tl/tl_clkrun2.py $f $CASE "$N" 1.83 $FL 2>&1 | grep -v Warn | tail -12; done
