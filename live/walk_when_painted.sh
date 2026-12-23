#!/bin/bash
# When a street folder is painted (two doors): measure its doors again, check it on the processor, paint its cars, walk it live.   live/walk_when_painted.sh <street folder> <pid of the painter> [rooms|streets|1] [play.py options]
s=$1; pid=$2; what=${3:-rooms}; shift 3; P=neural/.venv/bin/python; export PYTHONPATH=$PWD
while kill -0 "$pid" 2>/dev/null; do sleep 5; done
n=$($P -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" "$s/doors.json"); echo "$(date +%T) painter ended, $n doors"
[ "$n" -ge 2 ] || exit 3
CUDA_VISIBLE_DEVICES= $P -m live.refit_doors "$s" || exit 6
w=$what; [ "$what" = 1 ] && w="rooms streets"
CUDA_VISIBLE_DEVICES= $P live/check_block.py "$s" $w || exit 4
[ -d "$s/cars" ] || $P -m live.car_shop "$s" 2 || exit 5
echo "$(date +%T) walking"
$P live/play.py street="$s" scout="$what" people=5 filmed=1 wind=1 record=1 "$@"
echo "$(date +%T) done, code $?"
