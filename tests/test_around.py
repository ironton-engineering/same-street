"""One distance map per panorama, on a made-up street: a wall whose windows were measured wrong, a palm cut in two by the seam between two views, flat ground."""
import sys, unittest
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neural.around import TALL, as_view, behind_tables, footings, whole
from neural.memory import look_pose, pixel_rays
torch.set_num_threads(4)
EYE, h, w, HEAD = 1.65, 176, 320, 90.0
K = torch.tensor([[256., 0, 160], [0, 256., 88], [0, 0, 1]])
VIEWS = [(360 / 12 * k, 0.) for k in range(12)] + [(45. * k, p) for p in (34., -34.) for k in range(8)]


def scene(c):
    """True camera-z depth and surface direction: ground, walls 9 m left and right of the road, one trunk 0.4 m thick 6 m ahead."""
    o, d = c[:3, 3], pixel_rays(K, h, w) @ c[:3, :3].T
    t = torch.full((h, w), torch.inf); n = torch.zeros(h, w, 3)
    def hit(s, ok, nrm):
        nonlocal t, n
        m = ok & (s > 0.1) & (s < t); t = torch.where(m, s, t); n = torch.where(m[..., None], nrm, n)
    s = -o[2] / d[..., 2]; hit(s, d[..., 2] < 0, torch.tensor([0., 0, 1]))
    for x in (-9., 9.):
        s = (x - o[0]) / d[..., 0]; p = o + s[..., None] * d; hit(s, (p[..., 2] < 14) & (p[..., 1].abs() < 60), torch.tensor([-1. if x > 0 else 1., 0., 0]))
    q = o[:2] - torch.tensor([1.0, 6.0]); a, b, e = (d[..., :2] ** 2).sum(-1), (d[..., :2] * q).sum(-1), (q ** 2).sum() - 0.04
    disc = b * b - a * e; s = (-b - disc.clamp(min=0).sqrt()) / a; p = o + s[..., None] * d
    hit(s, (disc > 0) & (p[..., 2] < 7), torch.nn.functional.normalize((p - torch.tensor([1., 6., 0])) * torch.tensor([1., 1, 0]), dim=-1))
    return t, n @ c[:3, :3]


class Around(unittest.TestCase):
    def test_upright_flat_and_whole(self):
        cams = torch.stack([torch.as_tensor(look_pose((0, 0, EYE), HEAD + a, p)).float() for a, p in VIEWS]); true, nrm = zip(*(scene(c) for c in cams)); z = []
        for (a, p), t, c in zip(VIEWS, true, cams):
            pts = c[:3, 3] + torch.where(torch.isfinite(t), t, 0.)[..., None] * (pixel_rays(K, h, w) @ c[:3, :3].T)
            wrong = 1 + 0.06 * torch.sin(pts[..., 2] * 0.9)                                  # walls bulge with height
            t = torch.where(pts[..., 0].abs() > 8.9, t * wrong, t)
            trunk = (pts[..., :2] - torch.tensor([1., 6.])).norm(dim=-1) < 0.21
            z.append(torch.where(trunk & (p > 0), t * 1.15, t))                                # the slanted view puts the crown a metre further off
        dist, info = whole(torch.stack(z), torch.stack(nrm), cams, K, HEAD, EYE, h=480, w=1440, iters=600)
        print({k: round(v, 3) for k, v in info.items() if k != "foot" and k != "stand"}, info["stand"])
        self.assertGreater(info["lean_was"], 5); self.assertLess(info["lean"], 1.0)
        err = lambda c: torch.log(as_view(dist, c, K, h, w, HEAD) / scene(c)[0])
        c = cams[0]; e = err(c); t = scene(c)[0]; pts = c[:3, 3] + torch.where(torch.isfinite(t), t, 0.)[..., None] * (pixel_rays(K, h, w) @ c[:3, :3].T)
        ground = (pts[..., 2].abs() < 0.01) & (t < 12); self.assertLess(float(e[ground].abs().nanmedian()), 0.01)
        # one trunk: the same distance over the ground from its foot to its top
        top = []
        for p in (-10., 10., 25., 40.):
            c = torch.as_tensor(look_pose((0, 0, EYE), np.degrees(np.arctan2(6, 1)), p)).float(); v = as_view(dist, c, K, h, w, HEAD)
            ray = pixel_rays(K, h, w)[88, 160] @ c[:3, :3].T; top.append(float(v[88, 160] * ray[:2].norm()))
        print("trunk, metres away at -10, 10, 25, 40 degrees up:", [round(t, 2) for t in top]); self.assertLess(max(top) - min(top), 0.25)

    def test_a_front_stands_down_to_its_foot(self):
        """A wall 12 m away whose last 1.2 m slides towards the camera is straightened; a car in front of it is not touched."""
        import math
        h, w, eye = 960, 2880, 1.65
        lat = ((0.5 - (torch.arange(h) + 0.5) / h) * math.radians(TALL))[:, None].expand(h, w)
        ground = torch.where(lat < 0, eye / torch.sin(-lat).clamp(min=1e-3), torch.inf)
        wall = 12.0 / torch.cos(lat)
        up = eye + 12.0 * torch.tan(lat)
        true = torch.minimum(wall, ground)
        slide = torch.minimum(true, (12.0 - 1.5 * (1.2 - up).clamp(min=0)).clamp(min=3.0) / torch.cos(lat))
        slide = torch.minimum(slide, ground)
        slide[:, 1000:1300] = true[:, 1000:1300]
        car = (up[:, 1000:1300] < 1.0) & (lat[:, 1000:1300] > -math.atan(eye / 6.0))
        slide[:, 1000:1300] = torch.where(car, 6.0 / torch.cos(lat[:, 1000:1300]), slide[:, 1000:1300])
        out, info = footings(slide, eye)
        self.assertGreater(info["skirts"], 80)
        away = torch.ones(w, dtype=torch.bool); away[990:1310] = False
        self.assertLess(float(torch.nan_to_num(out / true - 1).abs()[:, away].flatten().kthvalue(int(0.999 * h * int(away.sum())))[0]), 0.03)
        self.assertTrue(torch.equal(out[:, 1010:1290], slide[:, 1010:1290]))

    def test_the_wall_behind_a_table_is_not_a_slide(self):
        """A wall 12 m away, a table 8 m away, and between the two the slide the depth model makes: the slide goes back to the wall, the table stays."""
        import math
        h, w, eye = 960, 2880, 1.65
        lat = ((0.5 - (torch.arange(h) + 0.5) / h) * math.radians(TALL))[:, None].expand(h, w)
        ground = torch.where(lat < 0, eye / torch.sin(-lat).clamp(min=1e-3), torch.inf)
        up = eye + 12.0 * torch.tan(lat)
        true = torch.minimum(12.0 / torch.cos(lat), ground)
        table = torch.zeros(h, w, dtype=torch.bool); table[:, 600:900] = True
        at8 = eye + 8.0 * torch.tan(lat)
        table &= (at8 < 0.8) & (at8 > 0)
        true = torch.where(table, 8.0 / torch.cos(lat), true)
        slide, top = true.clone(), 0.8
        between = torch.zeros_like(table); between[:, 600:900] = True
        between &= (at8 >= top) & (up < 1.9)
        k = ((up - 0.0) / 1.9).clamp(0, 1)
        slide[between] = ((8.0 + 4.0 * k) / torch.cos(lat))[between]
        out, info = behind_tables(slide, eye)
        inner = between.clone(); inner[:, :620] = False; inner[:, 880:] = False
        was, now = ((t / true - 1).abs()[inner].mean() for t in (slide, out))
        self.assertLess(float(now), 0.4 * float(was))
        self.assertTrue(torch.equal(out[table], slide[table]))

if __name__ == "__main__":
    unittest.main()
