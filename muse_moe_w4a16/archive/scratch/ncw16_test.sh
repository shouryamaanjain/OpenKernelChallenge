cd /work/muse_moe_w4a16
B="-DD1_PMAX=32,-DD1_LEAN,-DD1_DQA,-DD1_CHOIST,-DD1_CRED"
for F in "$B,-DD1_NCW16" "$B"; do
  echo "== native $F"; python3 dev/d1k_test.py --flags="$F" --reps 120 --check 30 2>&1 | grep -E "check|fixed|E=|all:|rror|WATCHDOG" | head -10
done
for F in "$B,-DD1_NCW16" "$B"; do
  echo "== grid80 $F"; python3 dev/d1k_test.py --flags="$F" --reps 100 --check 10 --grid 80 2>&1 | grep -E "check|E=|all:|rror" | head -8
done
