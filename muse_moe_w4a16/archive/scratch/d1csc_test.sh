cd /work/muse_moe_w4a16
# d1k_test.py takes /work/.gpu.lock itself: no outer flock
B="-DD1_PMAX=32,-DD1_LEAN,-DD1_DQA,-DD1_CHOIST,-DD1_CRED,-DD1_CPOLL2,-DD1_CPOLL3,-DD1_REDLEAN,-DD1_ONEGEN"
echo "== correctness CSC"; python3 dev/d1k_test.py --flags="$B,-DD1_CSC" --reps 20 --check 60 2>&1 | grep -E "check|CSC|FAIL|rror|WATCHDOG|E=" | head -12
for G in 0 80; do for F in "$B" "$B,-DD1_CSC" "$B" "$B,-DD1_CSC"; do
  echo "== grid $G $F" | sed 's/-DD1_PMAX=32,-DD1_LEAN,-DD1_DQA,-DD1_CHOIST,-DD1_CRED,-DD1_CPOLL2,-DD1_CPOLL3,-DD1_REDLEAN,-DD1_ONEGEN/B/'
  python3 dev/d1k_test.py --flags="$F" --reps 120 --check 0 --grid $G 2>&1 | grep -E "E=[234]|rror|WATCHDOG" | head -4
done; done
