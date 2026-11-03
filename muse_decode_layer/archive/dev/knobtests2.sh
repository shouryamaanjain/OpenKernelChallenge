#!/bin/bash
cd /work/muse_decode_layer
run() { tag=$1; shift; env "$@" python3 dev/run_judge.py /work/muse_decode_layer sub_v476.py --no-bench 2>&1 | grep -E "PASS|FAIL|Error|error:|Trace" | cut -c1-140 > dev/kt_$tag.log; echo "DONE $(grep -c 'test PASS' dev/kt_$tag.log) PASS $(grep -cE 'FAIL|Error|Trace' dev/kt_$tag.log) bad" >> dev/kt_$tag.log; }
run s10c6 MUSE_PSS=0 MUSE_PCAP8=6
run sqpc6 MUSE_PSS=0 MUSE_PSS16=5 MUSE_PCAP8=6
run sqp MUSE_PSS=0 MUSE_PSS16=5
echo ALLDONE > dev/kt2_all.done
