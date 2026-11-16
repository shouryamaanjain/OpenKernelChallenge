#!/bin/bash
# build_letters.sh: route_rows builds of the hardwired per-letter sources (src_w16_<letter>) into build/L_<letter>.*
# CPU only. Each must match the src_w16x macro build of the same option (checked by name-normalized SASS diff).
X="docker exec -e CUDA_VISIBLE_DEVICES= okc-serve bash"; T=/work/serving/research/b77/wpath/tools
for l in "$@"; do $X $T/cc.sh src_w16_$l route_rows L_$l > /dev/null & done; wait
