#!/bin/bash
# When the owner has closed ComfyUI: set the card to 450 W, as the owner chose on December 22 at 23:55 (575 W and 500 W dropped it), test it, and open it to the sprint.
cd /home/ironton/coding/same-street
others() { nvidia-smi --query-compute-apps=process_name --format=csv,noheader | grep -v "same-street/" ; }
clear=0
for i in $(seq 1 1400); do if [ -z "$(others)" ]; then clear=$((clear+1)); [ $clear -ge 3 ] && break; else clear=0; fi; sleep 5; done
if [ $clear -lt 3 ]; then echo "another program still has the card after about 2 hours: $(others)"; exit 2; fi
echo "Card free of other programs, seen at $(date +%T)"; sleep 5
exec 9>>.gpu.lock; flock 9
sudo -n nvidia-smi -pl 450 || { echo "could not set the limit"; exit 3; }
nvidia-smi --query-gpu=power.draw.instant,temperature.gpu,power.limit --format=csv,noheader -lms 200 > $1/load.csv 2>/dev/null & M=$!
timeout 240 neural/.venv/bin/python bench/load_test.py; C=$?
kill $M; X=$(journalctl -k -b --no-pager | grep -ciE "NVRM: Xid")
echo "load test exit $C, Xid lines $X, peak $(sort -t' ' -k1 -n -r $1/load.csv | head -1)"
if [ $C -eq 0 ] && [ "$X" -eq 0 ]; then echo "GPU ready $(date '+%F %T'), 450 W, load test passed" > sprint/GPU_READY; cat sprint/GPU_READY; else echo "NOT READY"; exit 4; fi
