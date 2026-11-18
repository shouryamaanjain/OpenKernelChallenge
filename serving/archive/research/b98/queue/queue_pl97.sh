#!/usr/bin/env bash
# Queue 97 (PL9q11 step 5, layout D; run inside rig/gpu_slot.sh): allocation recordings of snap-PL9q9 and snap-PL9q11a
# made the same way (research/b98/mem_lib.sh: -e64b2 at half scale, 24,576-row passes as three 8,192-row parts =
# judge 49,152 / 16,384, thresholds halved), replayed at the judge's rows (--pass-rows 49152 --scale 2): soft:10.5
# (the tree's 224 KiB a row) for both trees, fresh 32 users and the 1 / 4 / 16 / 32 ladder x3, seeds 1-3, ranks 1 and 2
# (the difference and its spread); for PL9q11 also the bounds 192 / 176 / 160 / 144 KiB a row (9.0 / 8.25 / 7.5 /
# 6.75 GiB), seed 1, ranks 1 and 2. Full replay lines in research/b98/replays-D.txt.
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
source /home/ubuntu/okc-work/serving/research/b98/mem_lib.sh
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
R=/home/ubuntu/okc-work/serving/research/b98/replays-D.txt
st "pl97-1 $(record mq9D /work/serving/snap-PL9q9 24576 4096)"
st "pl97-2 $(record mq11D /work/serving/snap-PL9q11a 24576 2048)"
{ for t in mq9D mq11D; do for r in 1 2; do analyze $t $r; done; done; } >> $R
for t in mq9D mq11D; do for r in 1 2; do for s in 1 2 3; do
  replay $t 49152 soft:10.5 32 1 $s $r >> $R; replay $t 49152 soft:10.5 1,4,16,32 3 $s $r >> $R
done; done; done
for g in 9.0 8.25 7.5 6.75; do for r in 1 2; do
  replay mq11D 49152 soft:$g 32 1 1 $r >> $R; replay mq11D 49152 soft:$g 1,4,16,32 3 1 $r >> $R
done; done
st "pl97-3 layout-D replays at the judge's rows (research/b98/replays-D.txt): $(grep -c 'users' $R) lines; ladder soft:10.5 seed 1 rank 1: $(grep 'mq9D soft:10.5 users 1,4,16,32 x3 seed 1 rank 1' $R | cut -d: -f3- | cut -c1-80) (q9) vs $(grep 'mq11D soft:10.5 users 1,4,16,32 x3 seed 1 rank 1' $R | cut -d: -f3- | cut -c1-80) (q11)"
st "queue pl97 done"
