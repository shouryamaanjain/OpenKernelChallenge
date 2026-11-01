#!/bin/bash
cd /work/muse_bf16_proj
python scratch/a2a/ab_two.py scratch/clpol/sub_clpol0.py scratch/clpol/sub_clpol1.py "router:8:('rqzc', 1, 16, 8, 4, 4096, 1, 3)" "router:32:('rqzc', 4, 16, 8, 8, 2304, 1, 3)" 2>&1 | grep -E "^AB|rror"
python scratch/a2a/ab_two.py scratch/clpol/sub_clpol0.py scratch/clpol/sub_clpol2.py "router:8:('rqzc', 1, 16, 8, 4, 4096, 1, 3)" "router:32:('rqzc', 4, 16, 8, 8, 2304, 1, 3)" 2>&1 | grep -E "^AB|rror"
echo "all done"
