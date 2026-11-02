cd /work/muse_moe_w4a16
B="-DD1_PMAX=32,-DD1_LEAN,-DD1_DQA,-DD1_CHOIST,-DD1_CRED"
for F in "$B,-DD1_ENDX=1" "$B,-DD1_REDLEAN" "$B,-DD1_DEPTH=3" "$B,-DD1_CPOLL2,-DD1_CPOLL3,-DD1_REDLEAN,-DD1_ONEGEN"; do
  echo "== native $F"; python3 dev/d1k_test.py --flags="$F" --reps 100 --check 40 2>&1 | grep -E "check|fixed|E=|all:|rror|WATCHDOG" | head -10
done
echo "== native base"; python3 dev/d1k_test.py --flags="$B" --reps 100 --check 10 2>&1 | grep -E "check|fixed|E=|all:|rror" | head -10
