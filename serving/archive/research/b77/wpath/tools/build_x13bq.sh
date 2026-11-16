#!/bin/bash
# snap-X13 with the A path's B fragments zero-initialized (src_x13bq), route_rows build + evaluation. CPU only.
W=/work/serving/research/b77/wpath; H=/home/ubuntu/okc-work/serving/research/b77/wpath
X="docker exec -e CUDA_VISIBLE_DEVICES= okc-serve bash"
$X $W/tools/cc.sh src_x13bq route_rows x13bq_route_rows > /dev/null
$X -c "cd $W && nice -n 19 nvdisasm -c build/x13bq_route_rows.cubin > sass/x13bq.nvdisasm"
$X -c "cd $W && nice -n 19 nvdisasm -c build/x13_route_rows.cubin > sass/x13.nvdisasm"
python3 -I $H/tools/evalbuild.py $H/sass/x13bq.nvdisasm $H/build/x13bq_route_rows.log x13bq > $H/sass/x13bq.eval
python3 -I $H/tools/evalbuild.py $H/sass/x13.nvdisasm $H/build/x13_route_rows.log x13 > $H/sass/x13.eval
