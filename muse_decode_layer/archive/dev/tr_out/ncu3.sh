cd /work/muse_decode_layer/dev
flock /work/.gpu.lock timeout 900 ncu --section WarpStateStats --section SourceCounters --section SchedulerStats -k regex:moe8_kernel -s 2 -c 1 -f -o ncu2/new16pb_v1_noload python3 moe8_ncu2.py /work/muse_decode_layer/sub_v169.py v1 -DM8_NCW=16 -DM8_NSLOT=3 -DM8_NOFUSED -DM8_NOLOAD -DM8_PROG -DM8_BULKRED 2>&1 | grep -v Warn | grep -v '^lt' | tail -3
ncu -i ncu2/new16pb_v1_noload.ncu-rep --page source --csv --print-source cuda,sass > ncu2/new16pb_v1_noload_cs.csv
ncu -i ncu2/new16pb_v1_noload.ncu-rep --page details --csv > ncu2/new16pb_v1_noload_det.csv
