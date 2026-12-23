#!/bin/bash
# The card's queue for after test run 1, starts without an agent:   systemd-run --user --collect --same-dir --unit=card0845 live/card_0845.sh
# Waits for unit testrun1, then: World's painting (neural/card_0845.sh), painted people and savings on a fresh copy of block6 (else on block4_live), row 13. At most 50 minutes.
# Stops before a step if sprint/HOLD exists, sprint/GPU_READY is gone, or the kernel reports an Xid. One line per step in live/out/card_0845.txt, logs beside it in live/out/card_0845/.
# Never writes to block5, block5_live, calder4 or calder4_live.   REHEARSE=1: says what it would run.   AFTER=<unit>: waits for another one
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
P=neural/.venv/bin/python; S=live/out/streets; L=live/out/card_0845; T=${OUT:-live/out/card_0845.txt}; mkdir -p $L
say() { echo "$(date +%T)  $*" >> "$T"; }
free() {        # may the next step have the card?
    [ -e sprint/GPU_READY ] || { say "stopped: sprint/GPU_READY is gone"; exit 0; }
    [ ! -e sprint/HOLD ] || { say "stopped: sprint/HOLD exists"; exit 0; }
    local log; log=$(journalctl -k -b --no-pager 2>&1); [ -n "$log" ] || { say "stopped: the kernel log cannot be read"; exit 0; }
    [ "$(grep -c 'NVRM: Xid' <<< "$log")" = 0 ] || { say "stopped: the kernel reports an Xid"; exit 0; }
}
step() {        # step <name> <seconds> <command>: in a unit of its own, so nothing of it is left on the card when its time is up
    local name=$1 most=$2 t=$SECONDS; shift 2
    if [ -n "$REHEARSE" ]; then say "$name (at most $most s): $*"; code=${FAIL:-0}; took=0; return $code; fi
    systemd-run --user --wait --collect --quiet --same-dir --unit="card0845-$name" -p RuntimeMaxSec="$most" -p TimeoutStopSec=30 bash -c "$* > $L/$name.log 2>&1"
    code=$?; took=$((SECONDS - t)); return $code
}
result() {      # the numbers of the last walks, one line each
    $P - "$@" <<'PY'
import json, sys, pathlib
for d in sys.argv[1:]:
    try: r = json.loads((pathlib.Path(d) / "run.json").read_text())["result"]
    except Exception: print(f"{d}: no result"); continue
    print(f"{d}: {r['fps_shown']} frames/s, new {r['chunk_ms_new']} ms, recalled {r['chunk_ms_recalled']} ms, one pass {r.get('one_pass')}, nearly all painted {r.get('nearly_all_painted')}, peak {r['peak_gib']} GiB, missed {r['missed']}, painted on the way {r['painted_on_the_way']}, {r['beyond_error'] or r['error'] or 'no error'}")
PY
}
walks() { ls -d live/out/runs/*_walk 2>/dev/null | while read -r d; do [ "$d" -nt "$L/$1.start" ] && echo "$d"; done; }

say "armed, waiting for ${AFTER:-testrun1}"
while systemctl --user is-active -q "${AFTER:-testrun1}"; do sleep 5; done
say "${AFTER:-testrun1} has ended"; free

painted=no
if [ -f neural/card_0845.sh ]; then
    if step paint 1000 bash neural/card_0845.sh; then say "a. World's painting: done in $took s"; painted=yes; else say "a. World's painting: FAILED (code $code after $took s), log $L/paint.log"; fi
else say "a. World's painting: skipped, neural/card_0845.sh does not exist"; fi

street=$S/block4_live
if [ $painted = yes ] && [ -f $S/block6/doors.json ]; then
    copy=$S/block6_live; [ ! -e $copy ] || copy=$S/block6_live_0845
    step prepare 360 live/ready.sh $S/block6 $copy rooms
    if [ $code = 0 ] && grep -q "missed \[\]" $L/prepare.log; then street=$copy; say "b. $copy prepared in $took s"
    else say "b. $copy not usable (code $code after $took s, $(grep -o 'missed .*' $L/prepare.log | cut -c1-80)), going on with $street"; fi
else say "b. no finished block6, going on with $street"; fi

free; touch $L/people.start
if step people 1200 live/try_people.sh $street; then say "b. people and savings on $street: done in $took s"; else say "b. people and savings on $street: FAILED (code $code after $took s), log $L/people.log"; fi
[ -n "$REHEARSE" ] || result $(walks people) | while read -r l; do say "   $l"; done

free; touch $L/row13.start
if step row13 420 $P -W ignore live/play.py street=bench/out/exp36b/mem_8m test=off grow=1 people=0 record=1; then say "c. row 13: done in $took s"; else say "c. row 13: FAILED (code $code after $took s), log $L/row13.log"; fi
[ -n "$REHEARSE" ] || result $(walks row13) | while read -r l; do say "   $l"; done
say "end"
