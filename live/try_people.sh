#!/bin/bash
# Card needed, about 15 minutes: paint four people into a street folder, then walk street, shop and bathroom twice: with painted people, all savings and faint=1, and once as it was before.
# Both walks print where the time of a chunk goes (prof=1).   live/try_people.sh <street folder of my own>
P=neural/.venv/bin/python; export PYTHONPATH=$PWD; s=$1; o="street=$s scout=rooms save=none people=5 cars=1 filmed=1 wind=1 record=1 prof=1"
[ -d "$s/people" ] || $P -W ignore -m live.people_shop "$s" 4 || echo "no painted people, walking with the rough ones"
echo "$(date +%T) with everything new"; $P -W ignore live/play.py $o faint=1 cut=film,look,pass secs=360
echo "$(date +%T) as before"; $P -W ignore live/play.py $o folk=0 secs=200
echo "$(date +%T) done"
