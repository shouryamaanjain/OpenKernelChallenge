#!/usr/bin/env bash
# Queue 98 (PL9q11 step 5, two-part layout; run inside rig/gpu_slot.sh): as pl97 for 16,384-row passes as two 8,192-row
# parts (judge 32,768 / 16,384): recordings of snap-PL9q11a and snap-PL9q9, replays at --pass-rows 32768: PL9q9 at
# soft:7.0 (224 KiB a row), PL9q11 at 7.0 / 6.0 / 5.5 / 5.0 / 4.5 (224 / 192 / 176 / 160 / 144), fresh 32 users and the
# ladder x3, seed 1, ranks 1 and 2. Full replay lines in research/b98/replays-2p.txt.
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
source /home/ubuntu/okc-work/serving/research/b98/mem_lib.sh
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
R=/home/ubuntu/okc-work/serving/research/b98/replays-2p.txt
st "pl98-1 $(record mq11T /work/serving/snap-PL9q11a 16384 2048)"
st "pl98-2 $(record mq9T /work/serving/snap-PL9q9 16384 4096)"
{ for t in mq9T mq11T; do for r in 1 2; do analyze $t $r; done; done; } >> $R
for r in 1 2; do
  replay mq9T 32768 soft:7.0 32 1 1 $r >> $R; replay mq9T 32768 soft:7.0 1,4,16,32 3 1 $r >> $R
  for g in 7.0 6.0 5.5 5.0 4.5; do
    replay mq11T 32768 soft:$g 32 1 1 $r >> $R; replay mq11T 32768 soft:$g 1,4,16,32 3 1 $r >> $R
  done
done
st "pl98-3 two-part replays at the judge's rows (research/b98/replays-2p.txt): $(grep -c 'users' $R) lines; ladder rank 1: $(grep 'users 1,4,16,32 x3 seed 1 rank 1' $R | sed 's/ users 1,4,16,32 x3 seed 1 rank 1//' | cut -c1-110 | tr '\n' ';')"
st "queue pl98 done"
