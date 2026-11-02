cd /work/muse_moe_w4a16
# both tools take /work/.gpu.lock themselves
B="-DD1_PMAX=32,-DD1_LEAN,-DD1_DQA,-DD1_CHOIST,-DD1_CRED,-DD1_CPOLL2,-DD1_CPOLL3,-DD1_REDLEAN,-DD1_ONEGEN"
for G in 0 80; do
  echo "== D1K synthetic E=6,7,8 grid $G"; python3 dev/d1k_test.py --flags="$B" --reps 60 --check 0 --grid $G --synthE 6,7,8 2>&1 | grep -E "E=|synth|rror" | head -8
  echo "== A path v1 (bs8) judge_local grid $G"; python3 tools/judge_local.py --only 8 --reps 60 --no-base $( [ $G -gt 0 ] && echo --grid $G ) sub_v242.py 2>&1 | tail -2
done
