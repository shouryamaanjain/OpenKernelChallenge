#!/bin/bash
# Waits for 90 s in a row without a rig server (checked every 5 s), then runs guarded.sh in okc-serve.
quiet=0
while [ $quiet -lt 18 ]; do
  if pgrep -f 'l[a]unch_server' > /dev/null; then quiet=0; else quiet=$((quiet + 1)); fi
  sleep 5
done
date -u +"quiet since %T minus 90 s: building"
docker exec -e V=o2 okc-serve bash /work/serving/research/b30/compile/guarded.sh && docker exec -e CUDA_VISIBLE_DEVICES= okc-serve nice -n 19 python3 -I /work/serving/research/b30/check_build.py o2 > /home/ubuntu/okc-work/serving/research/b30/check_o2.log 2>&1; grep -h "spill\|C75\|fatal" /home/ubuntu/okc-work/serving/research/b30/compile/o2/route_rows.log | sort | uniq -c
date -u +%T
