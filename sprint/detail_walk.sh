#!/bin/bash
# Four minutes of the card at most: the start place, 7 m down the street and into the shop with detail=1.   sprint/detail_walk.sh [street folder] [out folder]
# Saves nothing and changes no street. Start:  systemd-run --user --collect --same-dir --unit=detailwalk bash -c 'sprint/detail_walk.sh > live/out/jobs/detail/walk.log 2>&1'
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
[ -f sprint/GPU_READY ] || { echo "no sprint/GPU_READY"; exit 4; }
s=${1:-live/out/streets/block6_live}; o=${2:-live/out/jobs/detail/walk}; log=$o.play.log; mkdir -p "$o"; rm -f "$o/stop"; export PYTHONPATH=$PWD; since=$(date '+%F %T')
neural/.venv/bin/python -W ignore tests/pilot.py "$o" start:first,straight:go:7,shop_in:first street="$s" save=none people=5 cars=1 wind=1 record=0 prof=1 detail=1 > "$log" 2>&1 & p=$!
until grep -q "gpu lock after" "$log"; do sleep 1; kill -0 $p 2>/dev/null || break; done        # the clock starts when the card is ours
date; (sleep 210; touch "$o/stop"; sleep 15; kill $p 2>/dev/null) & t=$!; wait $p; echo "code $?"; kill $t 2>/dev/null; date
echo "Xid: $(journalctl -k --since "$since" 2>/dev/null | grep -c Xid)"; grep -A14 "chunks, \|frames/s" "$log" | tail -45
