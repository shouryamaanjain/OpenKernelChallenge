#!/usr/bin/env bash
# gpu-frontier analysis of the slot outputs (CPU only).
#   analyze.sh tp1 [NAME=tp1a]   -> NAME-graphs.txt, NAME-anatomy.txt
#   analyze.sh tp4 [NAME=tp4a]   -> NAME/twin_report.txt, NAME/twin_nsys.txt, NAME/graphs.txt, NAME/anatomy.txt
#   analyze.sh pool              -> pool_penalty.txt
set -uo pipefail
G=/home/ubuntu/okc-work/serving/research/b127/gpu-frontier
R=/home/ubuntu/okc-work/serving/rig
cd $G
case ${1:-} in
  tp1)
    N=${2:-tp1a}; DB=$N.sqlite
    python3 tgraphs.py $DB > $N-graphs.txt 2>&1; cat $N-graphs.txt
    {
      for gid in $(awk '/graphId/ && $5 >= 8 {print $4}' $N-graphs.txt | tr -d ':'); do
        echo "=== decode graph $gid"; python3 anatomy.py decode $DB --bs-graph $gid
      done
      echo "=== later-turn clusters"; python3 anatomy.py prefill $DB --list
    } > $N-anatomy.txt 2>&1
    ks=$(python3 anatomy.py prefill $DB --list 2>/dev/null | awk '$6 >= 12 && $6 <= 60 && $9 == "5," {gsub(":", "", $2); print $2}' | tr '\n' ' ')
    echo "later-turn cluster ids: $ks"
    [[ -n $ks ]] && python3 anatomy.py prefill $DB $ks >> $N-anatomy.txt 2>&1
    cut -c1-300 $N-anatomy.txt ;;
  tp4)
    N=${2:-tp4a}; D=$G/$N
    python3 $R/analysis/twin_report.py $D --min-rows 700 --layers 6 > $D/twin_report.txt 2>&1; cat $D/twin_report.txt | head -80
    python3 $R/analysis/twin_nsys.py $D --layers 6 > $D/twin_nsys.txt 2>&1; cat $D/twin_nsys.txt | cut -c1-260 | head -60
    python3 tgraphs.py $D/trace.sqlite > $D/graphs.txt 2>&1; cat $D/graphs.txt | cut -c1-250
    python3 $G/../../b99/census.py pids $D/trace.sqlite > $D/pids.txt 2>&1; cat $D/pids.txt ;;
  pool)
    python3 pool_penalty.py va_pool.out > pool_penalty.txt 2>&1; cat pool_penalty.txt ;;
  *) sed -n 2,5p $0 ;;
esac
