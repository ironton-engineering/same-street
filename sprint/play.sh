#!/bin/bash
# For a person at the PC: starts the game in a window, from the beginning.   sprint/play.sh [street folder]
# W A S D to walk, mouse to look, E to open and close doors, Esc to save and quit. The first picture takes about a minute and a half.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
s=${1:-live/out/streets/block6_live}; [ -f "$s/doors.json" ] || s=live/out/streets/block5_live
export PYTHONPATH=$PWD; exec neural/.venv/bin/python -W ignore live/play.py street="$s" save=live/out/saves/player new=1 people=5 cars=1 wind=1 record=1 faint=1 cut=film,look,pass
