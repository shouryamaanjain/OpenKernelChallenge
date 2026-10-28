#!/bin/bash
cd /work/muse_attention_decode
timeout 300 python scratch/vtest.py sub_v249.py 3,5,1,0 2>&1 | cut -c1-70
timeout 600 python scratch/vcustom.py sub_v249.py 'dict(batch=4, ctx=80000, heads="tp8", layer="full", spread="mixed", dist="coherent", page=1, seed=5);dict(batch=32, ctx=80000, heads="tp8", layer="full", spread="agentic", dist="coherent", page=1, seed=9, kv_scale=0.015625);dict(batch=7, ctx=30001, heads="tp8", layer="full", spread="agentic", page=1, seed=3);dict(batch=16, ctx=12000, heads="tp8", layer="full", spread="mixed", page=1, seed=11);dict(batch=16, ctx=80000, heads="tp8", layer="full", spread="agentic", dist="coherent", page=1, seed=21)' 2>&1 | grep -oE "[0-9] (PASS|FAIL).{0,50}"
timeout 900 python scratch/abtime.py 3,5 sub_v238.py sub_v248.py sub_v249.py 2>&1 | tail -2
