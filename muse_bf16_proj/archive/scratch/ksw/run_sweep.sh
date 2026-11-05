#!/bin/bash
cd /work/muse_decode_layer
K=/work/muse_bf16_proj/scratch/ksw
python3 $K/ab_k.py $K/k62d.py 200 'decode 1:sliding,decode 1:full' '[["A",{}],["OC1",{"_OPCAP1":1}],["OC3",{"_OPCAP1":3}],["OC4",{"_OPCAP1":4}],["PC2",{"_PCAP1":2}],["PC6",{"_PCAP1":6}],["OG104",{"_OGRID":104}],["OG108",{"_OGRID":108}],["OG112",{"_OGRID":112}],["A2",{}]]' > $K/s1.log 2>&1
python3 $K/ab_k.py $K/k62d.py 200 'verify 1:sliding,verify 1:full' '[["A",{}],["OC2",{"_OPCAP8":2}],["OC6",{"_OPCAP8":6}],["OC8",{"_OPCAP8":8}],["PC2",{"_PCAP8":2}],["PC6",{"_PCAP8":6}],["PD0",{"_PDEC8":0}],["G116",{"_OGRID8":116}],["G124",{"_OGRID8":124}],["A2",{}]]' > $K/s2.log 2>&1
python3 $K/ab_k.py $K/k62d.py 200 'decode 16:sliding,decode 16:full' '[["A",{}],["PC2",{"_PCAP8":2}],["PC6",{"_PCAP8":6}],["PD0",{"_PDEC8":0}],["PE6",{"_PREW_E":6}],["PE10",{"_PREW_E":10}],["A2",{}]]' > $K/s3.log 2>&1
echo done > $K/sweep.flag
