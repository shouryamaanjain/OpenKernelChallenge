cd /work/muse_moe_w4a16
for f in sub_v240x.py sub_v240r.py; do echo "== xbuild $f"; python3 tools/xbuild.py $f 2>&1 | grep -iE "REG|STACK|error" | head -4; done
echo "== hybcheck v240x"; python3 tools/hybcheck.py sub_v240x.py 2>&1 | tail -2
echo "== judge_local grid80 (v239 vs v240r vs v240x)"; python3 tools/judge_local.py --only 32,128,256 --reps 60 --no-base --grid 80 sub_v239.py sub_v240r.py sub_v240x.py 2>&1 | tail -10
echo "== judge_local native"; python3 tools/judge_local.py --only 32,128,256 --reps 60 --no-base sub_v239.py sub_v240r.py sub_v240x.py 2>&1 | tail -10
