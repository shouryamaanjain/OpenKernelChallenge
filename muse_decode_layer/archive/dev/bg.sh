#!/bin/bash
# run a command inside the okc container in the background, output to dev/tr_out/NAME.log, then NAME.done
# usage (host): bash dev/bg.sh NAME 'command...'
N=$1; shift
O=/home/ubuntu/okc-work/muse_decode_layer/dev/tr_out
rm -f $O/$N.log $O/$N.done
nohup docker exec okc bash -c "cd /work/muse_decode_layer/dev && $* " > $O/$N.log 2>&1 && touch $O/$N.done &
