#!/bin/bash
# The whole of a test run in one command, with nobody watching: tests/long_run.py says what it does.
#   sprint/test_run.sh <street folder> <name> [second=<folder>] [hours=2.25] [rehearse=1] [play.py options, e.g. people=5 cars=2]
# So that it goes on when every agent has stopped:
#   systemd-run --user --collect --same-dir --unit=<name> bash -c 'sprint/test_run.sh <street folder> <name> > sprint/out/<name>.log 2>&1'
# It plays the code as committed now, from a copy in sprint/out/<name>/code: edits made meanwhile do not reach it.
set -eu
cd "$(dirname "$(readlink -f "$0")")/.."; root=$PWD
[ $# -ge 2 ] || { grep '^#' "$0"; exit 2; }
street=$(readlink -f "$1"); out=$root/sprint/out/$2; shift 2
[ -e "$out" ] && mv "$out" "${out}_$(date +%H%M%S)"
mkdir -p "$out/code"; git rev-parse HEAD > "$out/commit.txt"; git archive HEAD | tar -x -C "$out/code"
git ls-files -o -i --exclude-standard --directory | grep -v __pycache__ | while read -r f; do f=${f%/}; [ -d "$out/code/$(dirname "$f")" ] && [ ! -e "$out/code/$f" ] && ln -s "$root/$f" "$out/code/$f"; done || true
[ -L "$out/code/.gpu.lock" ] || { touch .gpu.lock; ln -s "$root/.gpu.lock" "$out/code/.gpu.lock"; }
cd "$out/code"; exec "$root/neural/.venv/bin/python" -u tests/long_run.py "$out" "$street" "$root" "$@"
