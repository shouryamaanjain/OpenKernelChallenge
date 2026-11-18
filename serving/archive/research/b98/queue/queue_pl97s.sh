#!/usr/bin/env bash
# b98 queue 97r, part 2 (run inside rig/gpu_slot.sh after part 1): trace checks (CPU, research/b98/trace_q.py: no stock
# Marlin scratch may remain; the stock fused BF16 scratch of parts under the by-expert threshold is counted apart;
# row-independent blocks over-scaled by the replay), then the replays at the judge's rows (--scale 4), ranks 1 and 2,
# seeds 1-3, fresh 32 users x1 and the 1 / 4 / 16 / 32 ladder x3, from the three-part recordings qq9D / qq11cD:
#   layout D (--pass-rows 49152): snap-PL9q9 at 224 KiB a row (soft:10.5); snap-PL9q11c at 224 / 192 / 176 / 160 /
#   144 / 128 (10.5 / 9.0 / 8.25 / 7.5 / 6.75 / 6.0) -> research/b98/replays-Dq.txt
#   two parts (--pass-rows 32768, the same recordings rescaled): q9 at 224 (7.0); q11c at 7.0 / 6.0 / 5.5 / 5.0 / 4.5 /
#   4.0 -> research/b98/replays-Dq-at32k.txt
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
source /home/ubuntu/okc-work/serving/research/b98/mem_lib_q.sh
R=/home/ubuntu/okc-work/serving/research/b98/replays-Dq.txt
R2=/home/ubuntu/okc-work/serving/research/b98/replays-Dq-at32k.txt
for r in 1 2; do
  python3 /home/ubuntu/okc-work/serving/research/b98/trace_q.py alloc/qq9D $r --bf16-min 2048 > logs/traceq-qq9D-r$r.out 2>&1
  python3 /home/ubuntu/okc-work/serving/research/b98/trace_q.py alloc/qq11cD $r --bf16-min 1024 > logs/traceq-qq11cD-r$r.out 2>&1
done
marlin=$(grep -h "Marlin-sized blocks in all passes" logs/traceq-qq*-r[12].out | awk '{s += $NF} END {print s + 0}')
st "pl97r-3 trace checks (research/b98/trace_q.py, ranks 1-2 of both recordings): Marlin-sized blocks $marlin; stock fused BF16 scratch blocks q9 / q11c: $(grep -h 'stock fused BF16 scratch blocks' logs/traceq-qq9D-r[12].out | awk '{s += $NF} END {print s + 0}') / $(grep -h 'stock fused BF16 scratch blocks' logs/traceq-qq11cD-r[12].out | awk '{s += $NF} END {print s + 0}'); $(grep -h 'full pass' logs/traceq-qq11cD-r1.out | head -1 | sed 's/^ *//' | cut -c1-260)"
if [[ $marlin != 0 ]]; then st "pl97r STOPPED: stock Marlin scratch in the recordings (logs/traceq-*.out); no replays"; st "queue pl97s [b98] done"; exit 0; fi
{ for t in qq9D qq11cD; do for r in 1 2; do analyze_q $t $r; done; done; } >> $R
replay_at() {  # FILE PASS_ROWS TAG POLICY USERS REPS SEED RANK (replay_q with another --pass-rows)
  local out=logs/replay-$3-$4-p$2-u$5-s$7-r$8.out
  timeout 900 docker exec okc-serve python3 /work/serving/rig/analysis/alloc_replay.py /work/serving/rig/alloc/$3 --rank $8 --ladder --scale 4 \
    --pass-rows $2 --policy $4 --users $5 --reps $6 --seed $7 > $out 2>&1
  echo "$3 $4 users $5 x$6 seed $7 rank $8: $(grep -E 'users rep' $out | tail -1 | sed 's/^.*passes; reserved [0-9.]* GiB (//; s/ over the first pass.s start), allocated [0-9.]*,/ at end,/' | cut -c1-90)" >> $1
}
for r in 1 2; do for s in 1 2 3; do
  for u in "32 1" "1,4,16,32 3"; do
    replay_at $R 49152 qq9D soft:10.5 $u $s $r
    for g in 10.5 9.0 8.25 7.5 6.75 6.0; do replay_at $R 49152 qq11cD soft:$g $u $s $r; done
    replay_at $R2 32768 qq9D soft:7.0 $u $s $r
    for g in 7.0 6.0 5.5 5.0 4.5 4.0; do replay_at $R2 32768 qq11cD soft:$g $u $s $r; done
  done
done; done
st "pl97r-4 replays done: $(grep -c 'users' $R) lines (D) in research/b98/replays-Dq.txt, $(grep -c 'users' $R2) (two parts, rescaled) in replays-Dq-at32k.txt"
st "queue pl97s [b98] done"
