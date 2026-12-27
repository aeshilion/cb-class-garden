#!/bin/bash
# Only one Blender at a time on this machine: wait until no other one runs, then start.
# usage: run.sh scene.py --out DIR --months 0.5,3.9 ...
cd "$(dirname "$0")" || exit 1
script=$1; shift
quiet=0
while [ $quiet -lt 3 ]; do
  if pgrep -x Blender >/dev/null || pgrep -x blender >/dev/null; then quiet=0; sleep 4; else quiet=$((quiet + 1)); sleep 1; fi
done
exec /opt/homebrew/bin/blender -b --python-exit-code 1 --python "$script" -- "$@"
