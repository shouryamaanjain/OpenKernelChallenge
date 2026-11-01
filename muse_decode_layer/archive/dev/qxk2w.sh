#!/bin/bash
until grep -q DONE /work/muse_decode_layer/dev/qxk.log 2>/dev/null; do sleep 10; done
/work/muse_decode_layer/dev/qxk2.sh > /work/muse_decode_layer/dev/qxk2.log 2>&1
