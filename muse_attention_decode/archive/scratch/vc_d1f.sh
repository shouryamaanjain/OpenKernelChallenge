#!/bin/bash
cd /work/muse_attention_decode
C='dict(batch=1,ctx=80000,heads="tp8",layer="full",page=1,dist="coherent",seed=602);dict(batch=1,ctx=80001,heads="tp8",layer="full",page=1,dist="coherent",seed=5);dict(batch=1,ctx=79999,heads="tp8",layer="full",page=1,dist="edges",seed=6);dict(batch=1,ctx=10,heads="tp8",layer="full",page=1,dist="soft",seed=7);dict(batch=1,ctx=3001,heads="tp8",layer="full",page=1,dist="normal",seed=8);dict(batch=1,ctx=150001,heads="tp8",layer="full",page=1,dist="coherent",seed=9,kv_scale=0.015625);dict(batch=1,ctx=60000,heads="tp8",layer="full",page=1,dist="soft",seed=10);dict(batch=1,ctx=100003,heads="tp8",layer="full",page=1,dist="edges",seed=11)'
python3 scratch/vcustom.py $1 "$C"
