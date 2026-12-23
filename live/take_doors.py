"""Processor only, seconds: a block that was painted again apart from its shop takes over the measured doors and the moved rooms of the copy walked before.
If the shop is not the same, the doors are measured again (live/refit_doors.py, 1 minute).
python -m live.take_doors <painted folder> <new copy> <painted folder of before> <its copy with measured doors>"""
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

read = lambda p: json.loads(Path(p).read_text())
meta = lambda z: json.loads(str(z["meta"]))


def take(new, copy, old, done, say=print):
    new, copy, old, done = map(Path, (new, copy, old, done))
    assert not copy.exists(), f"{copy} is there already"
    shutil.copytree(new, copy)
    for name in ("cars", "sun.json"):
        if not (copy / name).exists() and (done / name).exists():
            (shutil.copytree if (done / name).is_dir() else shutil.copy)(done / name, copy / name)
    doors, spots = read(old / "doors.json"), read(new / "spots.json")
    rooms, why = {d["target_zone"] for d in doors}, None
    pick = lambda folder: [q for q in read(folder / "spots.json") if q["zone"] in rooms]
    if read(new / "doors.json") != doors or pick(new) != pick(old):
        why = "the doors or the places in the rooms differ"
    # A door is measured from the nearest place in the street, and from inside.
    near = {min((q for q in spots if q["zone"] == d["source_zone"]), key=lambda q: math.dist(q["pos"][:2], d["center"][:2]))["spot"] for d in doors if d["source_zone"] not in rooms}
    moved = []
    for p in sorted((new / "mem").glob("kf_*.npz")) if why is None else ():
        with np.load(p) as a:
            m = meta(a)
            if m["zone"] not in rooms and m["spot"] not in near:
                continue
            if not (old / "mem" / p.name).exists():
                why = f"{p.name} is new"; break
            with np.load(old / "mem" / p.name) as b:
                if meta(b) != m or not all(np.array_equal(a[k], b[k]) for k in ("rgb", "depth", "c2w", "K")):
                    why = f"place {m['spot']} in zone {m['zone']} was painted or measured again"; break
            if m["zone"] in rooms:
                moved.append(p.name)
    if why:
        from live.refit_doors import refit
        say(f"{why}: measuring the doors again"); refit(copy)
        return False
    for name in moved:
        shutil.copy(done / "mem" / name, copy / "mem" / name)
    shutil.copy(old / "doors.json", copy / "doors_before.json"); shutil.copy(done / "doors.json", copy / "doors.json")
    there = {(q["zone"], q["spot"]): q for q in pick(done)}
    (copy / "spots.json").write_text(json.dumps([there.get((q["zone"], q["spot"]), q) for q in spots], indent=1))
    say(f"same shop: doors, rooms ({len(moved)} pictures) and cars taken from {done}")
    return True


if __name__ == "__main__":
    take(*sys.argv[1:5])
