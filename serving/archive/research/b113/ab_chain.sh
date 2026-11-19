#!/usr/bin/env bash
# b113: three alternations of the server A/B (RIG_LAZY=1, as b110), each in its own GPU slot.
cd /home/ubuntu/okc-work/serving
rig/gpu_slot.sh b113-ab2 bash research/b113/ab_alt.sh 2 r4L r1N r1L r0
rig/gpu_slot.sh b113-ab3 bash research/b113/ab_alt.sh 3 r1L r0 r4L r1N
rig/gpu_slot.sh b113-ab4 bash research/b113/ab_alt.sh 4 r0 r1L r1N r4L
