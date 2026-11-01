#!/bin/bash
cd /work/muse_decode_layer
timeout 1200 python3 dev/m8il_local.py sub_v375.py d1s,d1f 2>&1 | grep -vE "^\s*$|Warning|warn" | tail -40 > dev/qm8il.log
echo DONE >> dev/qm8il.log
