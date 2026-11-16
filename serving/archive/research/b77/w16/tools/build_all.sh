#!/bin/bash
# build_all.sh: the four builds of snap-X13 (x13_*) and of the w16 tree (w16_*), plus the layout probes. CPU only.
T=/work/serving/research/b77/w16/tools
for v in rows8 rows32 full route_rows; do
  for t in x13 w16; do
    docker exec -e CUDA_VISIBLE_DEVICES= okc-serve bash $T/cc.sh src_$t $v ${t}_$v &
  done
  wait
  for t in x13 w16; do docker exec -e CUDA_VISIBLE_DEVICES= okc-serve bash $T/probe.sh src_$t $v probe_${t}_$v; done
done
