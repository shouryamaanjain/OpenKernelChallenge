#!/bin/bash
cd /work/muse_decode_layer
while ! grep -q "^DONE" dev/q369_seeds.log 2>/dev/null; do sleep 10; done
bash dev/q370.sh
