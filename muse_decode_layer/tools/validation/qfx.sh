#!/bin/bash
# full validation of a candidate: bash dev/qfx.sh sub_X.py TAG  (inside the okc container) -> dev/qf_TAG_{tests,sweep,seeds,qlen,big}.log
cd /work/muse_decode_layer
F=$1; T=$2
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer $F --no-bench 2>&1 | grep -E "PASS|FAIL|Error|error:|prepare|Trace" | cut -c1-160 > dev/qf_${T}_tests.log
echo DONE >> dev/qf_${T}_tests.log
MUSE_LT_SEARCH=0 timeout 3000 python3 dev/robust_sweep.py $F 2>&1 | grep -vE "^\s*$" | cut -c1-200 > dev/qf_${T}_sweep.log
echo DONE >> dev/qf_${T}_sweep.log
MUSE_LT_SEARCH=0 flock /work/.gpu.lock timeout 2400 python3 dev/seed_robust.py $F 21,22,23,24 2>&1 | grep -E "PASS|FAIL|rror|Trace" | cut -c1-200 > dev/qf_${T}_seeds.log
echo DONE >> dev/qf_${T}_seeds.log
timeout 2400 python3 dev/qlen_sweep.py $F 2>&1 | grep -E "^\[|graph|QLEN|Error|Trace" | cut -c1-200 > dev/qf_${T}_qlen.log
timeout 2400 python3 dev/big_sweep.py $F 2>&1 | grep -E "^\[|graph|QLEN|Error|Trace" | cut -c1-200 > dev/qf_${T}_big.log
echo "SUMMARY $F: tests $(grep -c 'test PASS' dev/qf_${T}_tests.log)/13 | $(grep 'SWEEP DONE' dev/qf_${T}_sweep.log) | seeds $(grep -c PASS dev/qf_${T}_seeds.log)/32 | $(grep QLEN dev/qf_${T}_qlen.log) | big $(grep QLEN dev/qf_${T}_big.log) | errs $(cat dev/qf_${T}_tests.log dev/qf_${T}_seeds.log | grep -cE 'FAIL|Error|Traceback')" | tee dev/qf_${T}_summary.log
