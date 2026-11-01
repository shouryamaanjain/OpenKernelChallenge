#!/bin/bash
# release build: pystrip (python comments / docstrings) -> deadstrip (never-defined #ifdef blocks) -> release2 (C comments / whitespace)
set -e
S=$(mktemp -d)
python3 dev/pystrip.py "$1" $S/p1.py >/dev/null
python3 dev/deadstrip.py $S/p1.py $S/p1d.py >/dev/null
python3 dev/release2.py $S/p1d.py "$2" | tail -1
rm -rf $S
