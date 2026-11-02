#!/bin/bash
# D1K staggered second start-up TMA (D1_STAG ns) vs the production flag set; native and grid 80
BASE="-DD1_PMAX=32,-DD1_LEAN,-DD1_DQA,-DD1_CHOIST,-DD1_CRED,-DD1_CPOLL2,-DD1_CPOLL3,-DD1_REDLEAN,-DD1_ONEGEN"
for g in 132 80; do
  for v in "" "-DD1_STAG=300" "-DD1_STAG=600" "-DD1_STAG=1000"; do
    echo "== grid $g [$v]"
    docker exec okc python3 /work/muse_moe_w4a16/dev/d1k_test.py --grid $g --reps 150 --check 4 --flags="$BASE${v:+,$v}" 2>&1 | grep -E "check:|E=2:|E=3:|E=4:|all:|rror"
  done
done
