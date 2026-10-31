#!/bin/bash
cd /work/muse_attention_decode
C='dict(batch=32,ctx=80000,heads="tp8",layer="sliding",page=1,q_len=8,spread="agentic",dist="soft",seed=611);dict(batch=32,ctx=3000,heads="tp8",layer="sliding",page=1,q_len=8,spread="mixed",dist="edges",seed=5);dict(batch=32,ctx=60000,heads="tp8",layer="sliding",page=1,q_len=8,spread="agentic",dist="normal",seed=6,kv_scale=0.015625);dict(batch=32,ctx=2047,heads="tp8",layer="sliding",page=64,q_len=8,dist="coherent",seed=7)'
python3 scratch/vcustom.py sub_v373g32.py "$C"
