#!/usr/bin/env bash
# Queues pl33, pl34 (stopped by hand Nov 17 11:45 UTC to free the card) and pl35, back to back.
cd /home/ubuntu/okc-work/serving/rig
tests/chain/queue_pl34c.sh > logs/queue_pl34c.out 2>&1
echo "queue pl32 done (requeue marker) $(date -u +%T)" >> logs/chain-pl.status
tests/chain/queue_pl33.sh > logs/queue_pl33.out 2>&1
tests/chain/queue_pl34.sh > logs/queue_pl34.out 2>&1
tests/chain/queue_pl35.sh > logs/queue_pl35.out 2>&1
tests/chain/queue_pl36.sh > logs/queue_pl36.out 2>&1
