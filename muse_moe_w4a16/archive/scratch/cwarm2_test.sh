cd /work/muse_moe_w4a16
B="-DD1_PMAX=32,-DD1_LEAN,-DD1_DQA,-DD1_CHOIST"
for F in "$B,-DD1_CWARM2" "$B,-DD1_CWARM2,-DD1_CNTHINT,-DD1_ONEGEN"; do
  echo "== native $F"; python3 dev/d1k_test.py --flags="$F" --reps 60 --check 40 2>&1 | grep -E "check|fixed|E=|all:|rror|WATCHDOG" | head -10
done
