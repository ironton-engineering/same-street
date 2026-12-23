"""First GPU job of the sprint: can the spot painter make a room, and the second district, as well as it makes the street?
neural/.venv/bin/python sprint/first_probe.py [coral] [calder] -> pictures in bench/out/sprint_probe/. World rewrote it on December 22 to use Spots.room."""
import sys, time
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, torch
from PIL import Image
from live.gpu import gpu_lock
from neural.imagine import Imaginer, Painter
from neural.lift import Lifter
from neural.memory import Memory, look_pose
from neural.spot import Spots
from world.context_router import ContextRouter
out = R / "bench/out/sprint_probe"; out.mkdir(parents=True, exist_ok=True); H, W = 704, 1280; do = sys.argv[1:] or ["coral", "calder"]
save = lambda x, n: Image.fromarray((x * 255 + .5).clamp(0, 255).byte().cpu().numpy()).save(out / n, quality=90)
load = lambda p: torch.from_numpy(np.asarray(Image.open(p).convert("RGB").resize((W, H), Image.LANCZOS)).copy()).cuda()
tell = lambda n, o: print(n, {k: round(v, 1) if isinstance(v, float) else v for k, v in o.items() if k not in ("plan", "pano", "torn", "dist")}, f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
def moved(mem, K, pos, name, sky):
    rows = [torch.cat([(lambda r: r["rgb"] * r["known"][..., None])(mem.render(look_pose((pos[0] + a * .6, pos[1] + a * .8, pos[2]), y), K, H, W, None, allow_sky=sky))[::2, ::2] for y in (90, 180, 270, 0)], 1) for a in (0, 1, 2)]; save(torch.cat(rows), name)
with torch.no_grad(), gpu_lock():
    L, P = Lifter(), Painter(fast=True)
    for d, name in (("coral", "coral_mile"), ("calder", "calder_bend")):
        if d not in do: continue
        r = ContextRouter.from_spec(R / f"specs/{name}"); refs = sorted((R / f"specs/{name}/references").glob("*.png")); txt = {a.zone_id: a.prompt for a in r.anchors}
        if d == "calder":                                   # the street, no code written for it
            photo = load(refs[0]); K = L(photo)["K"].cpu().numpy(); mem = Memory(); S = Spots(Imaginer(mem, K, H, W, painter=P, lifter=L), print); a = r.anchors[0]
            SC = f"{a.prompt} {a.visual_meta['opposing_terrace']}. {a.visual_meta['overhead']}"; o = S.first(photo, (0., -20., 1.65), 90., SC, seeds=range(4)); tell("street", o); save(o["pano"], f"{d}_street.jpg"); moved(mem, K, (0., -20., 1.65), f"{d}_street_move.jpg", True)
        photo = load(refs[1]); K = L(photo)["K"].cpu().numpy(); mem = Memory(); S = Spots(Imaginer(mem, K, H, W, painter=P, lifter=L), print); pos = (0., -11., 1.65)
        shut = S.shut(photo); save(shut.float() / 255, f"{d}_shut.jpg"); o = S.room(shut, pos, 90., txt[5], zone=5); tell("shop", o); save(o["pano"], f"{d}_shop.jpg"); moved(mem, K, pos, f"{d}_shop_move.jpg", False)
        mem = Memory(); S.im = Imaginer(mem, K, H, W, painter=P, lifter=L); o = S.room(None, pos, 90., txt[6], private=True, zone=6); tell("bathroom", o); save(o["pano"], f"{d}_bathroom.jpg"); moved(mem, K, pos, f"{d}_bathroom_move.jpg", False)
