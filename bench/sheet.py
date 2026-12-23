"""Contact sheet: python bench/sheet.py out.jpg n a.mp4 b.mp4 ...  (one row per video, n columns)"""
import sys, numpy as np, imageio.v2 as iio
from PIL import Image
out, n, *vids = sys.argv[1:]; n = int(n); rows = []
for v in vids:
    f = [x for x in iio.get_reader(v)]
    rows.append(np.hstack([np.array(Image.fromarray(f[int(round(i * (len(f) - 1) / (n - 1)))]).resize((640, 352), 3)) for i in range(n)]))
    print(v, len(f), f[0].shape)
Image.fromarray(np.vstack(rows)).save(out, quality=90)
