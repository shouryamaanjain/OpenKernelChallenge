cd /work/muse_moe_w4a16
# d1k_test.py takes /work/.gpu.lock itself: no outer flock
B="-DD1_PMAX=32,-DD1_LEAN,-DD1_DQA,-DD1_CHOIST,-DD1_CRED"
for G in 0 80; do for F in "$B" "$B,-DD1_TMACUT" "$B" "$B,-DD1_TMACUT"; do
  echo "== grid $G $F"; python3 dev/d1k_test.py --flags="$F" --reps 120 --check 0 --grid $G 2>&1 | grep -E "fixed|E=|all:|rror|WATCHDOG" | head -8
done; done
