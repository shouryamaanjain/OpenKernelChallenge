#!/bin/bash
cd /work/muse_bf16_proj/scratch/dgrs
python dgrstest.py pooler 128 128,64,2,108,0 128,64,2,108,1 128,64,2,112,1 128,64,2,108,2 128,64,2,108,3
python dgrstest.py unpooler 128 128,64,1,8,0 128,64,1,8,1 128,64,1,12,1 128,64,1,8,2 128,64,1,8,3
