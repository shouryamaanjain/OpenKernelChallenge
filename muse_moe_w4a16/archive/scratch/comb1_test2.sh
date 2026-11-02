cd /work/muse_moe_w4a16
B="-DD1_PMAX=32,-DD1_LEAN,-DD1_DQA,-DD1_CHOIST"
for F in "$B,-DD1_COMB1,-DD1_COMB1P" "$B" "$B,-DD1_COMB1,-DD1_COMB1P" "$B"; do
  echo "== native $F"; python3 dev/d1k_test.py --flags="$F" --reps 160 --check 20 2>&1 | grep -E "check|fixed|E=|all:|rror|WATCHDOG" | head -12
done
