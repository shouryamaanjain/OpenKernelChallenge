#!/bin/bash
# D1K with 2 CTAs per SM (half ring each) vs the production flag set, native (grid 132 vs 264)
BASE="-DD1_PMAX=32,-DD1_LEAN,-DD1_DQA,-DD1_CHOIST,-DD1_CRED,-DD1_CPOLL2,-DD1_CPOLL3,-DD1_REDLEAN,-DD1_ONEGEN"
echo "== base grid 132"
docker exec okc python3 /work/muse_moe_w4a16/dev/d1k_test.py --grid 132 --reps 120 --check 6 --flags="$BASE" 2>&1 | grep -E "check:|E=2:|E=3:|E=4:|all:|rror"
for v in "-DD1_MINB=2,-DD1_NSLOT=2,-DD1_NBB=2,-DD1_DEPTH=1" "-DD1_MINB=2,-DD1_NSLOT=2,-DD1_NBB=2,-DD1_DEPTH=2"; do
  echo "== 2cta [$v] grid 264"
  docker exec okc python3 /work/muse_moe_w4a16/dev/d1k_test.py --grid 264 --reps 120 --check 6 --flags="$BASE,$v" 2>&1 | grep -E "check:|E=2:|E=3:|E=4:|all:|rror"
done
