cd /work/muse_moe_w4a16
# d1k_test.py takes /work/.gpu.lock itself
B="-DD1_PMAX=32,-DD1_LEAN,-DD1_DQA,-DD1_CHOIST,-DD1_CRED,-DD1_CPOLL2,-DD1_CPOLL3,-DD1_REDLEAN,-DD1_ONEGEN"
for G in 80 0; do echo "== swprof grid $G"; python3 dev/d1k_test.py --flags="$B,-DD1_PROF,-DD1_SWPROF" --reps 40 --check 0 --trace --grid $G 2>&1 | grep -E "E=|swprof|rror" | head -24; done
