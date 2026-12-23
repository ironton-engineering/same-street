#!/bin/bash
# When a street folder is painted (two doors): measure its doors again, check it on the processor, paint its cars, walk it live.   live/walk_when_painted.sh <street folder> <pid of the painter> [rooms|streets|1|gate2] [play.py options]
# spec=<folder in specs/>: the district, if it is not Coral Mile. cars=<folder>: take the painted cars from there. copy=<folder>: leave the painter's folder alone and work on a copy. gate2: the Tester's own walk and report instead of the scout's.
s=$1; pid=$2; what=${3:-rooms}; shift 3; P=neural/.venv/bin/python; export PYTHONPATH=$PWD
while kill -0 "$pid" 2>/dev/null; do sleep 5; done
n=$($P -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" "$s/doors.json"); echo "$(date +%T) painter ended, $n doors"
[ "$n" -ge 2 ] || exit 3
[ -z "$copy" ] || { [ ! -e "$copy" ] || exit 7; cp -r "$s" "$copy"; s=$copy; }
[ -z "$spec" ] || echo "$spec" > "$s/spec.txt"
[ -z "$cars" -o -d "$s/cars" ] || cp -r "$cars" "$s/cars"
CUDA_VISIBLE_DEVICES= $P -m live.refit_doors "$s" || exit 6
w=$what; [ "$what" = 1 -o "$what" = gate2 ] && w="rooms streets"
CUDA_VISIBLE_DEVICES= $P live/check_block.py "$s" $w || exit 4
[ -d "$s/cars" ] || [[ " $* " != *" cars="* ]] || $P -m live.car_shop "$s" 2 || exit 5
echo "$(date +%T) walking"
if [ "$what" = gate2 ]; then $P tests/walk_game.py plan=gate2 street="$s" people=5 "$@"
else $P live/play.py street="$s" scout="$what" people=5 filmed=1 wind=1 record=1 "$@"; fi
echo "$(date +%T) done, code $?"
