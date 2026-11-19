#!/usr/bin/env bash
# b117: lines that differ between two spec-rig server logs (lookup on vs off), after stripping timestamps, pids,
# numbers and pager statistics.   research/b117/log_diff.sh LOG_ON LOG_OFF
set -uo pipefail
norm() {
  grep -v -E "decode x[0-9]+|extend T=|GET /model_info|POST /generate|freeze_gc|^\s+(\^|File|raise|return|sock|self|response|conn|resp|r =|retries)" "$1" \
    | sed -E 's/^\[[0-9-]+ [0-9:]+\] //; s/pid=[0-9]+/pid=N/g; s/0x[0-9a-f]+/0xN/g; s/[0-9]+(\.[0-9]+)?/N/g' | sort -u
}
diff <(norm "$1") <(norm "$2") | grep -E '^[<>]' | sed 's/^</ON  only:/; s/^>/OFF only:/'
