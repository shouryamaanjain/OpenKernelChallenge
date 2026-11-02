#!/bin/bash
# usage: scratch/mkcand.sh out.py "<d1k flags comma list>" [finld]
# builds a candidate from sub_v234 (hybrid base) + the current dev/d1k.py with the given D1K flags, optionally + FINLD on
set -e
cd /home/ubuntu/okc-work/muse_moe_w4a16
OUT=$1; FL=$2; FIN=$3
python3 tools/embed_d1k.py sub_v234.py /tmp/claude-1000/-home-ubuntu-okc-work-muse-moe-w4a16/5aa992a5-e872-4056-ad4a-7842eddddfd3/scratchpad/cand_tmp.py "$FL"
if [ "$FIN" = "finld" ]; then
  python3 tools/patch_finld.py /tmp/claude-1000/-home-ubuntu-okc-work-muse-moe-w4a16/5aa992a5-e872-4056-ad4a-7842eddddfd3/scratchpad/cand_tmp.py /tmp/claude-1000/-home-ubuntu-okc-work-muse-moe-w4a16/5aa992a5-e872-4056-ad4a-7842eddddfd3/scratchpad/cand_tmp2.py
  python3 - <<PY
s=open('/tmp/claude-1000/-home-ubuntu-okc-work-muse-moe-w4a16/5aa992a5-e872-4056-ad4a-7842eddddfd3/scratchpad/cand_tmp2.py').read()
old='_X_MAIN_DEFINES = ("-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1", "-DOKC_FWARM=64")'
assert s.count(old)==1
s=s.replace(old, old[:-1]+', "-DOKC_FINLD=1")')
open('$OUT','w').write(s)
print('wrote $OUT (with FINLD)')
PY
else
  cp /tmp/claude-1000/-home-ubuntu-okc-work-muse-moe-w4a16/5aa992a5-e872-4056-ad4a-7842eddddfd3/scratchpad/cand_tmp.py $OUT; echo "wrote $OUT"
fi
