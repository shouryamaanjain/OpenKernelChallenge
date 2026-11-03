cd /work/muse_moe_w4a16
for v in "" "-Xptxas=--register-usage-level=8" "-Xptxas=--register-usage-level=10" "-Xptxas=--register-usage-level=2" "-Xptxas=-O2"; do
  echo "== variant [$v]"
  timeout 1200 python dev/d1k_test.py --flags=-DD1_PMAX=32,-DD1_LEAN,-DD1_DQA,-DD1_CHOIST,-DD1_CRED,-DD1_CPOLL2,-DD1_CPOLL3,-DD1_REDLEAN,-DD1_ONEGEN${v:+,$v} --reps 120 --check 4 --base sub_v277.py 2>&1 | grep -E "^E=|^all|FAIL|check:|rror"
done
