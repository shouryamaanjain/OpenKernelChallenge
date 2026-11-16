#!/bin/bash
cd /home/ubuntu/okc-work/serving/research/b74/sass
for i in a b c d; do tools/build_all.sh src_$i $i rows8 rows32 full route_rows; done
for i in e f g; do tools/build_all.sh src_$i $i attn; done
