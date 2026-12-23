#!/bin/bash
# Processor only: copy a painted folder, measure its doors again, walk it through.   [spec=<district>] live/ready.sh <painted folder> <copy> rooms|streets ...
P=neural/.venv/bin/python; export PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=; s=$1; c=$2; shift 2
[ ! -e "$c" ] || { echo "$c is there already"; exit 7; }
cp -r "$s" "$c" && { [ -z "$spec" ] || echo "$spec" > "$c/spec.txt"; } && $P -W ignore -m live.refit_doors "$c" && $P -W ignore live/check_block.py "$c" "$@" && echo "$(date +%T) $c ready"
