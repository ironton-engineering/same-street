"""`direct=1` (live/direct.py) on a recorded run, on the processor, with the game's own paintings and places: python live/show_direct.py <street folder> <run folder> <cache of live/show_detail.py paint> <out folder> <a-b> ...
The recording doesn't say where people stood, so they are missing here; in the game their outline keeps the model's frame."""
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "live"), str(ROOT / "tests")]
import cpu_card  # noqa: F401
import json
import numpy as np
import torch

from live.direct import Direct
from live.torn import build, load
from live.weather import Air
from neural.film import Door, Recall
from world.emergent import EmergentWorld

torch.set_num_threads(4); street, run, cache, out = map(Path, sys.argv[1:5]); want = [n for r in sys.argv[5:] for a, b in [r.split("-")] for n in range(int(a), int(b) + 1)]; out.mkdir(parents=True, exist_ok=True)
argv, sys.argv = sys.argv, ["x"]
from live.show_detail import painted, shown
log = np.fromfile(run / "frames.f64"); log = log[:len(log) // 18 * 18].reshape(-1, 18); poses, K = log[:, :16].reshape(-1, 4, 4), np.array(json.loads((run / "K.json").read_text()))
spots, doors = json.loads((street / "spots.json").read_text()), json.loads((street / "doors.json").read_text()); rooms = {d["target_zone"] for d in doors}; outside = [q for q in spots if q["zone"] not in rooms]
near = {q["spot"] for n in want for q in sorted(outside, key=lambda q: np.hypot(*(np.array(q["pos"][:2]) - poses[n][:2, 3])))[:2]}
mem = build(load(street, near), street); w = EmergentWorld.from_spec(ROOT / "specs/coral_mile", device="cpu", memory=None); w.add_doors(doors); w.player.room_id = None
rec = Recall(mem, None, K); rec.faint = True; rec.doors = [Door(d, mem._t) for d in w.doorways()]; d, f = Direct(rec, Air(mem.sky, blows=70)), shown(run, set(want))
for n in want:
    t, p = time.time(), poses[n]; w.player.pos[:] = p[:3, 3] - [0, 0, 1.65]; q = painted(cache, n); q["depth"] = q["depth"].float(); d.when = {id(p): log[n, 16] % 1000}
    r = d(torch.from_numpy(f[n])[None], [p], state=dict(w.state), zones=w.own_zone_ids(), kept={id(p): q})[0]; np.save(out / f"{n}.npy", r.numpy())
    light = {k: [round(float(q), 2) for q in v] for k, v in d.light.items()}; over = f", going over from {d.old[0]}" if d.old else ""
    print(f"{n}: place {d.place}{over}, painting on {100 * d.share[-1]:.0f}%, model/painting {light}, pushed {d.pushed}, {time.time() - t:.0f} s", flush=True)
