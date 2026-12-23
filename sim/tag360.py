"""Marks an mp4 as a 360 video, so that players let you look around. python3 sim/tag360.py in.mp4 out.mp4"""
import struct, sys, uuid
d = open(sys.argv[1], "rb").read()
def boxes(a, b):
    while a < b:
        n, t = struct.unpack(">I4s", d[a:a + 8]); h = 8
        if n == 1: n = struct.unpack(">Q", d[a + 8:a + 16])[0]; h = 16
        yield t, a, n, h; a += n
top = {t: (a, n, h) for t, a, n, h in boxes(0, len(d))}; m, mn, mh = top[b"moov"]; assert m > top[b"mdat"][0], "the index must come last"
t, tn = next((a, n) for k, a, n, h in boxes(m + mh, m + mn) if k == b"trak"); G = "".join(f"<GSpherical:{k}>{v}</GSpherical:{k}>" for k, v in (("Spherical", "true"), ("Stitched", "true"), ("StitchingSoftware", "Blender"), ("ProjectionType", "equirectangular")))
x = f'<?xml version="1.0"?><rdf:SphericalVideo xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns:GSpherical="http://ns.google.com/videos/1.0/spherical/">{G}</rdf:SphericalVideo>'.encode()
u = struct.pack(">I4s", 24 + len(x), b"uuid") + uuid.UUID("ffcc8263-f855-4a93-8814-587a02521fdd").bytes + x
open(sys.argv[2], "wb").write(d[:m] + struct.pack(">I", mn + len(u)) + d[m + 4:t] + struct.pack(">I", tn + len(u)) + d[t + 4:t + tn] + u + d[t + tn:])
