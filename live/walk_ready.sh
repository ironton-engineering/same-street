#!/bin/bash
# Gate 2 on the block, then the second district from the street to the bathroom and out. Both folders are copies that live/ready.sh has prepared.   live/walk_ready.sh <block> <second district>
P=neural/.venv/bin/python; export PYTHONPATH=$PWD
echo "$(date +%T) gate 2 on $1"; $P tests/walk_game.py plan=gate2 street="$1" people=5 cars=1; echo "$(date +%T) code $?"
echo "$(date +%T) walking $2"; $P live/play.py street="$2" scout=rooms save=none people=5 filmed=1 wind=1 record=1; echo "$(date +%T) code $?"
