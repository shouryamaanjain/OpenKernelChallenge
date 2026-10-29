#!/bin/bash
cd /work/muse_attention_decode
timeout 900 python scratch/vtest_custom.py sub_v315.py "{\"batch\": 1, \"ctx\": 80000, \"heads\": \"tp8\", \"layer\": \"full\", \"page\": 1, \"q_len\": 8, \"dist\": \"edges\"}" "{\"batch\": 1, \"ctx\": 3000, \"heads\": \"tp8\", \"layer\": \"full\", \"page\": 1, \"q_len\": 8}" 2>&1 | grep -v Warn | tail -2
flock /work/.gpu.lock timeout 1500 python scratch/abtime.py 7,7,7,7 sub_v315.py sub_v331.py sub_v329.py 2>&1 | grep -v Warn | tail -4
echo DONE
