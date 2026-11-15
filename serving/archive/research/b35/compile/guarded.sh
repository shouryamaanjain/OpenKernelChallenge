#!/bin/bash
# build.sh in its own process group, killed if a rig server starts meanwhile; refuses to start while one runs.
cd /work/serving/research/b35/compile
if pgrep -f 'l[a]unch_server' > /dev/null; then echo "a rig server is running: not compiling"; exit 1; fi
setsid ./build.sh > build.out 2>&1 &
BPID=$!
while kill -0 $BPID 2>/dev/null; do
  if pgrep -f 'l[a]unch_server' > /dev/null; then kill -TERM -- -$BPID; echo "a rig server started: builds aborted" | tee -a build.out; break; fi
  sleep 2
done
wait $BPID 2>/dev/null
cat build.out
