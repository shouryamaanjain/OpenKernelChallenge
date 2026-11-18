#!/usr/bin/env bash
# b98 queue 98q (run inside rig/gpu_slot.sh): the TWO-PART layout recorded as such (lead 14:55): snap-PL9q11c at quarter
# scale, 8,192-row passes as two 4,096-row parts (judge: 32,768 / 16,384 with chunked-prefill-size 32768), otherwise as
# pl97r (research/b98/mem_lib_q.sh, -e128h64bl, lending + pull, thresholds / 4, by expert from 1,024); trace check;
# replays at --pass-rows 32768 --scale 4 under 224 / 192 / 176 / 160 / 144 / 128 KiB a row (7.0 / 6.0 / 5.5 / 5.0 /
# 4.5 / 4.0 GiB), fresh 32 users x1 and the ladder x3, seeds 1-3, ranks 1-2 -> research/b98/replays-2pq.txt.
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
source /home/ubuntu/okc-work/serving/research/b98/mem_lib_q.sh
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
R=/home/ubuntu/okc-work/serving/research/b98/replays-2pq.txt
st "pl97r-5 $(QCHUNK=8192 record_q qq11cT /work/serving/snap-PL9q11c 1024)"
for r in 1 2; do python3 /home/ubuntu/okc-work/serving/research/b98/trace_q.py alloc/qq11cT $r --bf16-min 1024 > logs/traceq-qq11cT-r$r.out 2>&1; analyze_q qq11cT $r >> $R; done
for r in 1 2; do for s in 1 2 3; do for g in 7.0 6.0 5.5 5.0 4.5 4.0; do
  out=logs/replay-qq11cT-soft:$g-p32768-u32-s$s-r$r.out
  timeout 900 docker exec okc-serve python3 /work/serving/rig/analysis/alloc_replay.py /work/serving/rig/alloc/qq11cT --rank $r --ladder --scale 4 --pass-rows 32768 --policy soft:$g --users 32 --reps 1 --seed $s > $out 2>&1
  echo "qq11cT soft:$g users 32 x1 seed $s rank $r: $(grep -E 'users rep' $out | tail -1 | sed 's/^.*passes; reserved [0-9.]* GiB (//; s/ over the first pass.s start), allocated [0-9.]*,/ at end,/' | cut -c1-90)" >> $R
  out=logs/replay-qq11cT-soft:$g-p32768-uL-s$s-r$r.out
  timeout 900 docker exec okc-serve python3 /work/serving/rig/analysis/alloc_replay.py /work/serving/rig/alloc/qq11cT --rank $r --ladder --scale 4 --pass-rows 32768 --policy soft:$g --users 1,4,16,32 --reps 3 --seed $s > $out 2>&1
  echo "qq11cT soft:$g users 1,4,16,32 x3 seed $s rank $r: $(grep -E 'users rep' $out | tail -1 | sed 's/^.*passes; reserved [0-9.]* GiB (//; s/ over the first pass.s start), allocated [0-9.]*,/ at end,/' | cut -c1-90)" >> $R
done; done; done
st "pl97r-6 two-part recording: Marlin-sized blocks $(grep -h 'Marlin-sized blocks in all passes' logs/traceq-qq11cT-r[12].out | awk '{s += $NF} END {print s + 0}'); replays $(grep -c 'users' $R) lines in research/b98/replays-2pq.txt"
st "queue pl98q [b98] done"
