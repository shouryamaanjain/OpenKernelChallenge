#!/bin/bash
cd /work/muse_bf16_proj
for c in "('wqxp', 4, 3, 4, 134624768, 2)" "('wqxp', 4, 3, 4, 134616576, 2)"; do timeout 1500 python scratch/pp/onecand.py scratch/a2a/sub_veb1.py pooler:128 "$c" 2>&1 | grep -E "ONECAND|rror|Error" | tail -3; done
for c in "('wqxp', 4, 3, 2, 134623232, 0)" "('wqxp', 4, 3, 2, 134615040, 0)"; do timeout 1500 python scratch/pp/onecand.py scratch/a2a/sub_veb1.py unpooler:128 "$c" 2>&1 | grep -E "ONECAND|rror|Error" | tail -3; done
