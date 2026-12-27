#!/bin/bash
# Renders all films in batches, so that another Blender on this machine gets its turn in between. Existing pictures are kept.
# usage: tools/render.sh OUT
out=$1; cd "$(dirname "$0")/blender" || exit 1
batch() { # name from to extra...
  local name=$1 a=$2 end=$3; shift 3
  mkdir -p "$out/$name"
  while [ "$a" -lt "$end" ]; do
    local b=$((a + 96)); [ $b -gt "$end" ] && b=$end
    ./run.sh scene.py --out "$out/$name" --frames $a:$b --samples 48 "$@" >> "$out/$name.log" 2>&1 || return 1
    a=$b
  done
}
batch walk 0 289 --walk 5.95,8.95 --per-month 288 --size 1920x1080 && batch thuja 0 745 --shot thuja --size 1600x900 && batch thuja 756 757 --shot thuja --size 1600x900 && batch bulbs 0 444 --shot bulbs --size 1600x900 && batch plant 0 708 --shot planting --size 1600x900 && batch planted 696 792 --shot planted --size 1600x900
