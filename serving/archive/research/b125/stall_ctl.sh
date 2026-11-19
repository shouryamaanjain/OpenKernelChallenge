#!/usr/bin/env bash
# b125 control: withdrawn at 18:20 UTC (the admission code is stock: the patch touches no file under srt/managers or
# srt/mem_cache, so the tree without the lookup would only show stock's own behaviour; the GPU time goes to the ladder).
echo "b125-stallctl: withdrawn, not run $(date -u +%T)" >> /home/ubuntu/okc-work/serving/rig/logs/chain-pl.status
exit 0
