#!/bin/bash
# Starts the "late" lane once the "extra" lane has finished its three configurations.
cd /home/ubuntu/okc-work/serving/research/b108
until [ "$(grep -c '' results/lane-extra.log 2>/dev/null)" -ge 3 ]; do sleep 10; done
CUDA_VISIBLE_DEVICES="" python3 campaign.py late > results/lane-late.log 2>&1
