"""python bench/frames.py out.png idx a.mp4 b.mp4 ... : the same frame from each video, stacked at full size"""
import sys, numpy as np, imageio.v2 as iio
out, i, *v = sys.argv[1:]
iio.imwrite(out, np.vstack([iio.get_reader(p).get_data(int(i)) for p in v]))
