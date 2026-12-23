"""Stand on Tram Street and turn all the way round. Two fronts work outwards and meet behind the player."""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch
from PIL import Image
from neural.imagine import INSTRUCTION, SPREAD, Imaginer, Painter
from neural.lift import Lifter, ground_scale
from neural.memory import Memory, look_pose, fill_holes
from world import EmergentWorld
OUT = ROOT / "bench/out/exp08"; OUT.mkdir(parents=True, exist_ok=True)
H, W = 704, 1280; STEP = 15
spec = sys.argv[1] if len(sys.argv) > 1 else "calder_bend"
ref = sorted((ROOT / f"specs/{spec}/references").glob("*.png"))[0]
rgb = torch.from_numpy(np.asarray(Image.open(ref).convert("RGB").resize((W, H), Image.LANCZOS)).copy()).cuda()
L = Lifter(); g = L(rgb); K = g["K"].cpu().numpy()
mem = Memory(); ew = EmergentWorld.from_spec(ROOT / f"specs/{spec}", device="cuda", memory=mem)
start = ew.camera_pose(); pos = start[:3, 3]; yaw0 = float(np.degrees(np.arctan2(start[1, 2], start[0, 2])))
ruler = ground_scale(g["depth"], g["K"], mem._t(start), 1.65); print(f"yaw 0 picture 0: ruler {ruler}")
mem.add(rgb, g["depth"] * (ruler or 1), start, K, None, "reference photograph", {})
yaws = [yaw0 + s * STEP * k for k in range(1, 180 // STEP + 1) for s in (-1, 1)]
HERE = {"calder_bend": "Standing in the middle of a wet asphalt town street with tram tracks and yorkstone pavements, small northern English mill town, dark red brick terraces, overhead tram wires, heavy overcast sky, light drizzle, muted natural colours. Unedited documentary photograph. "}
def around(y):      # what is in view this way, until the router says it itself
    a = (y - yaw0 + 180) % 360 - 180
    return HERE["calder_bend"] + ("The street runs away between brick shops and houses." if 40 < abs(a) < 130 else
        "Across the road, seen square on, stands a plain two-storey brick terrace with small shopfronts." if abs(a) >= 130 else "Brick terraces and shops line the street.")
scenes = {y: around(y) if "local" in sys.argv else ew.tick_state(H, W, look_pose(pos, y), K)["prompt"] for y in yaws}
P = Painter(fast=True); P.encode([SPREAD + s for s in scenes.values()]); I = Imaginer(mem, K, H, W, painter=P, lifter=L)
t0 = time.time(); pics = {yaw0: rgb}
for i, y in enumerate(yaws):
    o = I.look(look_pose(pos, y), scenes[y], seed=i)
    if o["painted"]:
        pics[y] = o["new"]
        print(f"yaw {y - yaw0:+5.0f}: missing {o['missing']:.2f} {o['seconds']:.1f}s tries {o['tries']} scale {o['scale']:.3f} ruler {o['ruler'] or 0:.3f} resid {o['resid_pct'] or 0:.1f}% p90 {o['p90_pct'] or 0:.0f}% split {o['split']:.2f}", flush=True)
print(f"full turn: {len(mem.frames)} pictures, {time.time() - t0:.0f}s, memory {mem.bytes() / 2**20:.0f} MiB")
mem.save(OUT / f"mem_{spec}")
Kp = np.array([[W / 2 / np.tan(np.radians(15)), 0, W / 2], [0, W / 2 / np.tan(np.radians(15)), 1000], [0, 0, 1]], np.float32)
strip = [mem.render(look_pose(pos, yaw0 + 180 - 15 - 30 * k), Kp, 2000, W) for k in range(12)]
strip = torch.cat([torch.nn.functional.interpolate(torch.where(r["known"][..., None], r["rgb"], .5).permute(2, 0, 1)[None], scale_factor=.25, mode="area")[0].permute(1, 2, 0) for r in strip], 1)
strip = (strip * 255).byte().cpu().numpy(); n = strip.shape[1] // 2
Image.fromarray(np.vstack([strip[:, :n], strip[:, n:]])).save(OUT / f"pano_{spec}.jpg", quality=92)
