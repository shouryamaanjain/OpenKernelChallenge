#!/bin/bash
cd /work/muse_attention_decode
C='dict(batch=16,ctx=80000,heads="tp8",layer="full",page=1,q_len=8,spread="agentic",dist="coherent",seed=610);dict(batch=32,ctx=80000,heads="tp8",layer="full",page=1,q_len=8,spread="agentic",dist="coherent",seed=612);dict(batch=32,ctx=80000,heads="tp8",layer="sliding",page=1,q_len=8,spread="agentic",dist="soft",seed=611);dict(batch=16,ctx=120000,heads="tp8",layer="full",page=1,q_len=8,spread="mixed",dist="edges",seed=13,kv_scale=0.015625)'
python3 scratch/vcustom.py $1 "$C"
