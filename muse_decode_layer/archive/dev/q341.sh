#!/bin/bash
# queued v341 validation: 13 tests, then a PRK 0 / 1 timeline A/B at d16 (2 rounds)
cd /work/muse_decode_layer
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_v341r.py --no-bench 2>&1 | grep -E "PASS|FAIL|rror|prepare" | cut -c1-160 > dev/q341_tests.log
for r in 1 2; do for pk in 0 1; do
  MUSE_PRK=$pk TL_SHAPES=d16s,d16f timeout 1500 python dev/tl_local.py dev/tl/tl_v341.py 2>&1 | grep -E "^TL (d|v)" | sed "s/^/PRK=$pk r$r /" >> dev/q341_tl.log
done; done
echo DONE >> dev/q341_tl.log
