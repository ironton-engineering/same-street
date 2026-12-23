"""python bench/grid.py video.mp4 out.jpg [n=12] [cols=3]: evenly spaced frames as a grid"""
import sys, numpy as np, imageio.v2 as iio
from PIL import Image
v, out, *r = sys.argv[1:]; n = int(r[0]) if r else 12; c = int(r[1]) if len(r) > 1 else 3
f = [x for x in iio.get_reader(v)]; t = [np.array(Image.fromarray(f[round(i * (len(f) - 1) / (n - 1))]).resize((640, 352), 3)) for i in range(n)]
Image.fromarray(np.vstack([np.hstack(t[i:i + c]) for i in range(0, n, c)])).save(out, quality=88)
