"""Normal camera views cut from a 360 picture, to judge palms, walls and ground by eye (processor only).
python sprint/views.py <pano.jpg> <out.jpg>   Top two rows look 15 degrees up, the last row looks 38 degrees down."""
import sys
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates


def view(pano, yaw, pitch, fov=70, w=900, h=600):
    H, W = pano.shape[:2]; f = w / 2 / np.tan(np.radians(fov / 2))
    x, y = np.meshgrid(np.arange(w) - w / 2, np.arange(h) - h / 2)
    n = np.sqrt(x * x + y * y + f * f); x, y, z = x / n, y / n, f / n
    c, s = np.cos(np.radians(pitch)), np.sin(np.radians(pitch))
    lon = np.arctan2(x, y * s + z * c) + np.radians(yaw); lat = np.arcsin(np.clip(y * c - z * s, -1, 1))
    u = (lon / (2 * np.pi) + .5) % 1 * W; v = lat / (2 * np.pi) * W + H / 2  # same degrees per pixel both ways
    return np.stack([map_coordinates(pano[..., i], [v, u], order=1, mode="nearest") for i in range(3)], -1).astype(np.uint8)


if __name__ == "__main__":
    P = np.asarray(Image.open(sys.argv[1]).convert("RGB")).astype(float)
    rows = [[(-150, 15), (-90, 15), (-30, 15)], [(30, 15), (90, 15), (150, 15)], [(-120, -38), (0, -38), (120, -38)]]
    Image.fromarray(np.vstack([np.hstack([view(P, *a) for a in r]) for r in rows])).save(sys.argv[2], quality=88)
