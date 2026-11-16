#!/bin/bash
# build_w16x.sh TAG [nvcc -D flags...]: route_rows build of src_w16x (NSLOT 3, 224 / 56 unless overridden) into
# build/x_TAG.*, its nvdisasm into sass/x_TAG.nvdisasm and the evalbuild.py report into sass/x_TAG.eval.
# CPU only (CUDA_VISIBLE_DEVICES empty in the container; nice -n 19 in cc.sh).
tag=$1; shift
W=/work/serving/research/b77/wpath
X="docker exec -e CUDA_VISIBLE_DEVICES= okc-serve bash"
$X $W/tools/cc.sh src_w16x route_rows x_$tag "$@" > /dev/null
$X -c "cd $W && nice -n 19 nvdisasm -c build/x_$tag.cubin > sass/x_$tag.nvdisasm 2>/dev/null"
H=/home/ubuntu/okc-work/serving/research/b77/wpath
python3 -I $H/tools/evalbuild.py $H/sass/x_$tag.nvdisasm $H/build/x_$tag.log "$tag $*" > $H/sass/x_$tag.eval
grep -i "error" $H/build/x_$tag.log | head -3 >> $H/sass/x_$tag.eval
