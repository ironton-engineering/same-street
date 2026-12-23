"""How far up or down was a photo's camera pointing? Read from the road itself, so the stored street comes out level."""
import torch
from neural.memory import pixel_rays


@torch.no_grad()
def camera_tilt(depth: torch.Tensor, K: torch.Tensor, near: float = 25.0, seed: int = 0) -> tuple[float, float, float]:
    """(pitch up in degrees, roll in degrees, share of the lower half that is flat ground). Scale of the depth doesn't matter."""
    h, w = depth.shape
    g = torch.Generator(depth.device).manual_seed(seed)
    p = depth[..., None] * pixel_rays(K, h, w)
    ok = torch.isfinite(depth)
    ok[: h // 2] = False
    ok &= depth < depth[ok].median() * 4
    q = p[ok]
    q = q[torch.randint(len(q), (20000,), generator=g, device=q.device)]
    t = q[torch.randint(len(q), (6000, 3), generator=g, device=q.device)]
    n = torch.nn.functional.normalize(torch.linalg.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), dim=-1)
    n = -n * n[:, 1:2].sign()                                       # camera y points down, so "up" has negative y
    d = (n * t[:, 0]).sum(-1)
    fit = ((q @ n.T - d).abs() < 0.03 * d.abs()).float().mean(0) * (n[:, 1] < -0.85)
    k = int(fit.argmax())
    near_plane = q[(q @ n[k] - d[k]).abs() < 0.03 * d[k].abs()]
    c = near_plane - near_plane.mean(0)
    up = torch.linalg.svd(c.T @ c)[0][:, 2]
    up = -up * up[1].sign()
    return float(torch.rad2deg(torch.asin(up[2]))), float(torch.rad2deg(torch.asin(up[0]))), float(fit[k])
