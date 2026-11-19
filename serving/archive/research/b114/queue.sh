#!/usr/bin/env bash
# b114 GPU queue after the first pair: q13b pair (c, q against a), C on snap-PL9q13, BF16-last-layer pair, C on q13b.
cd /home/ubuntu/okc-work/serving
st() { echo "$1 $(date -u +%T)" >> rig/logs/chain-pl.status; }
until grep -q "PAIR done" rig/logs/b114-pair.out; do sleep 20; done
NAME=b114-pair rig/gpu_slot.sh b114-pair-q13b bash research/b114/pair2.sh "c q" > rig/logs/b114-pair-q13b.out 2>&1
st "b114-pair-q13b done: $(grep -E 'KV PAIR|^PASS|^FAIL|SCENARIO|DRAFTS|STEPS|=== ' rig/logs/b114-pair-q13b.out | tr '\n' ';' | cut -c1-600)"
rig/gpu_slot.sh b114-C bash research/b114/rung_c.sh /work/serving/snap-PL9q13 c > rig/logs/b114-C.out 2>&1
NAME=b114-pairbf MODEL=-e128/../../../research/b114/models/muse-L6-e128b2 LOADF=dummy LENGTHS=12300,9000,2x4500,300 \
  XENV="RIG_BF16_RANDOM=1 RIG_SORT_BF16_MIN=1024 RIG_SORT_BF16_BLOCK=2048 RIG_LOG_SORTED=1" \
  rig/gpu_slot.sh b114-pairbf bash research/b114/pair2.sh "a b p c q" > rig/logs/b114-pairbf.out 2>&1
st "b114-pairbf done: $(grep -E 'KV PAIR|^PASS|^FAIL|SCENARIO|DRAFTS|STEPS|=== ' rig/logs/b114-pairbf.out | tr '\n' ';' | cut -c1-600)"
rig/gpu_slot.sh b114-Cb bash research/b114/rung_c.sh /work/serving/research/b114/tree-q13b cb > rig/logs/b114-Cb.out 2>&1
st "b114-queue done"
