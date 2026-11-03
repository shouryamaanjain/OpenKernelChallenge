#!/bin/bash
# 13 tests of sub_v476.py under knob env overrides (one run each): dev/kt_<tag>.log
cd /work/muse_decode_layer
run() { tag=$1; shift; env "$@" python3 dev/run_judge.py /work/muse_decode_layer sub_v476.py --no-bench 2>&1 | grep -E "PASS|FAIL|Error|error:|Trace" | cut -c1-140 > dev/kt_$tag.log; echo "DONE $(grep -c 'test PASS' dev/kt_$tag.log) PASS $(grep -cE 'FAIL|Error|Trace' dev/kt_$tag.log) bad" >> dev/kt_$tag.log; }
run s10 MUSE_PSS=0
run q12 MUSE_PSS16=6
run p8 MUSE_PSS16=1
run s10q12 MUSE_PSS=0 MUSE_PSS16=6
run c6 MUSE_PCAP8=6
echo ALLDONE > dev/kt_all.done
