#!/bin/bash
for fl in "" "-DD1_REDSPIN" "-DD1_PMAX=32" "-DD1_DEPTH0=3" "-DD1_DEPTH=3" "-DD1_NSLOT=5,-DD1_DEPTH0=4" "-DD1_REDSPIN,-DD1_PMAX=32,-DD1_DEPTH0=3"; do
  echo "== [$fl]"
  docker exec okc python3 /work/muse_moe_w4a16/dev/d1k_test.py --grid 80 --reps 120 --check 4 --flags="$fl" 2>&1 | grep -E "E=2:|E=3:|E=4:|all:"
done
