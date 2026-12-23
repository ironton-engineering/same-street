#!/bin/bash
# Four minutes of the card at most: the start place, 7 m down the street and into the shop with the painting on the screen (direct=1; OPTIONS="detail=1" for the other one).   sprint/detail_walk.sh [street folder] [out folder]
# Plays on a copy of the street and saves nothing. Start:
#   systemd-run --user --collect --same-dir --unit=detailwalk bash -c 'sprint/detail_walk.sh > live/out/jobs/detail/walk.log 2>&1'
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
[ -f sprint/GPU_READY ] || { echo "no sprint/GPU_READY"; exit 4; }
from=${1:-live/out/streets/block6_live}; s=live/out/jobs/detail/street; n=$(ls "$from"/mem/kf_*.npz | grep -vc tmp); all=$(ls live/out/streets/block6_live/mem/kf_*.npz | wc -l)
[ "$n" -eq "$all" ] || { echo "$from has $n of $all pictures, not finished"; exit 5; }
rm -rf "$s"; cp -r --reflink=auto "$from" "$s"
o=${2:-live/out/jobs/detail/walk}; log=$o.play.log; mkdir -p "$o"; rm -f "$o/stop"; export PYTHONPATH=$PWD; since=$(date '+%F %T')
neural/.venv/bin/python -W ignore tests/pilot.py "$o" start:first,straight:go:7,shop_in:first street="$s" save=none people=5 cars=1 wind=1 record=0 prof=1 ${OPTIONS:-direct=1} > "$log" 2>&1 & p=$!
until grep -q "gpu lock after" "$log"; do sleep 1; kill -0 $p 2>/dev/null || break; done        # the clock starts when the card is ours
date; (sleep 210; touch "$o/stop"; sleep 15; kill $p 2>/dev/null) & t=$!; wait $p; echo "code $?"; kill $t 2>/dev/null; date
echo "Xid: $(journalctl -k --since "$since" 2>/dev/null | grep -c Xid)"; grep -A14 "chunks, \|frames/s" "$log" | tail -45
