#!/bin/bash
# build_all.sh SRC TAG [variants...]: compile each variant of SRC into build/TAG_<variant>.*
src=$1; tag=$2; shift 2
vars=${@:-rows8 rows32 full route_rows attn}
for v in $vars; do docker exec -e CUDA_VISIBLE_DEVICES= okc-serve bash /work/serving/research/b74/sass/tools/cc.sh $src $v ${tag}_$v; done
