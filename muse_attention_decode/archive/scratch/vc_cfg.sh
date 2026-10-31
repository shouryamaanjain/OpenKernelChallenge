#!/bin/bash
cd /work/muse_attention_decode
C1='dict(batch=1,ctx=80000,heads="tp8",layer="full",page=1,dist="coherent",seed=602);dict(batch=1,ctx=100003,heads="tp8",layer="full",page=1,dist="edges",seed=11);dict(batch=1,ctx=10,heads="tp8",layer="full",page=1,dist="soft",seed=7)'
C2='dict(batch=1,ctx=80000,heads="tp8",layer="full",page=1,q_len=8,dist="coherent",seed=608);dict(batch=1,ctx=150001,heads="tp8",layer="full",page=1,q_len=8,dist="edges",seed=3,kv_scale=0.015625);dict(batch=1,ctx=7,heads="tp8",layer="full",page=1,q_len=8,dist="soft",seed=4)'
C3='dict(batch=16,ctx=80000,heads="tp8",layer="sliding",page=1,q_len=8,spread="agentic",dist="soft",seed=609);dict(batch=16,ctx=3000,heads="tp8",layer="sliding",page=1,q_len=8,spread="mixed",dist="edges",seed=5);dict(batch=16,ctx=60000,heads="tp8",layer="sliding",page=1,q_len=8,spread="agentic",dist="normal",seed=6,kv_scale=0.015625)'
python3 scratch/vcustom.py sub_v373k16.py "$C1"
python3 scratch/vcustom.py sub_v373h16.py "$C2"
python3 scratch/vcustom.py sub_v373c4.py "$C3"
