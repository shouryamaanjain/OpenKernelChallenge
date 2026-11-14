#!/bin/bash
# Batch 30: at the first 30 s without a rig server (the guard aborts the builds within 2 s if one starts), CPU-build o2 and o2a (all four builds each, nice 19) and write
# research/b30/check_o2.log and check_o2a.log (spills, ptxas warnings, token-build SASS against wt-b, registers).
quiet=0
while [ $quiet -lt 6 ]; do
  if pgrep -f 'l[a]unch_server' > /dev/null; then quiet=0; else quiet=$((quiet + 1)); fi
  sleep 5
done
date -u +"quiet: building o2 o2a at %T"
docker exec -e V="o2 o2a" okc-serve bash /work/serving/research/b30/compile/guarded.sh
for v in o2 o2a; do
  docker exec -e CUDA_VISIBLE_DEVICES= okc-serve nice -n 19 python3 -I /work/serving/research/b30/check_build.py $v \
    > /home/ubuntu/okc-work/serving/research/b30/check_$v.log 2>&1
  echo "$v: $(grep -h 'spill stores' /home/ubuntu/okc-work/serving/research/b30/compile/$v/route_rows.log | sort -u | tr '\n' ' ')"
  tail -1 /home/ubuntu/okc-work/serving/research/b30/check_$v.log
done
date -u +%T
