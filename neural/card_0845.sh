#!/bin/bash
# Paints the rooms that block6 still misses (café, laundry) and puts them into it. At most ten minutes of card time, no agent needed.   neural/card_0845.sh
# Works on a copy: block6 is only replaced when every shop has its door and its room. Exit code 0 only then. The block without them stays as block6_street.
cd "$(dirname "$0")/.." || exit 1
O=live/out/streets; new=$O/block6_rooms; P=neural/.venv/bin/python; log=live/out/block6_rooms.log
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTORCH_ALLOC_CONF=expandable_segments:True
[ -f $O/block6/doors.json ] || { echo "no block6"; exit 2; }
rm -rf $new; cp -r $O/block6 $new || exit 2
timeout -k 10 600 $P -W ignore -m neural.block specs/coral_mile $new insides > $log 2>&1; code=$?
grep "^\[" $log | cut -c1-300; [ $code = 0 ] || { echo "painting ended with code $code"; tail -3 $log; exit 3; }
CUDA_VISIBLE_DEVICES= $P - $new <<'C' || exit 4
import collections, glob, json, sys
import numpy as np
from world.context_router import ContextRouter
new = sys.argv[1]; spots, doors = (json.load(open(f"{new}/{n}.json")) for n in ("spots", "doors"))
rooms = {a.zone_id: a.slug for a in ContextRouter.from_spec("specs/coral_mile").anchors if a.kind == "interior"}
pics = collections.Counter(json.loads(str(np.load(f)["meta"]))["spot"] for f in glob.glob(new + "/mem/kf_*.npz"))
missing = [s for z, s in rooms.items() if z not in {d["target_zone"] for d in doors} or z not in {p["zone"] for p in spots}]
thin = [p["name"] for p in spots if pics[p["spot"]] < 20]
print(len(spots), "places,", len(doors), "doors, rooms without a door or a picture:", missing, "places with pictures missing:", thin)
sys.exit(bool(missing or thin))
C
rm -rf $O/block6_street; mv $O/block6 $O/block6_street && mv $new $O/block6 && echo "block6 is complete"
