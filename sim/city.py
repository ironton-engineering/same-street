"""A made-up street in Blender where every distance is known. It measures the engine; the engine never sees it as a game world.

blender -b --factory-startup -P sim/city.py -- <out folder> spots 0,4,8,12,16     true pictures, distances and object numbers at those metres
blender -b --factory-startup -P sim/city.py -- <out folder> video 16 12 1920       360 walk: metres, frames per second, width

The street runs along +x, the camera walks on it at y = 0, 1.65 m up. Pictures are panoramas in the engine's own layout (360 x 120 degrees,
middle = heading 0). Object numbers: kind * 1000 + which one, kinds are in KINDS. Everything here is drawn by this file.
"""
import math, os, random, sys
import bpy
import numpy as np
from mathutils import Matrix, Vector

KINDS = {1: "ground", 2: "wall", 3: "trunk", 4: "crown", 5: "sign", 6: "car", 7: "street furniture", 8: "window", 9: "balcony"}
R = random.Random(7)
argv = sys.argv[sys.argv.index("--") + 1:]
OUT = os.path.abspath(argv[0]); MODE = argv[1]
os.makedirs(OUT, exist_ok=True)
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
scene = bpy.context.scene


# ------------------------------------------------------------ materials, all from noise
def mat(name, col, rough=0.8, spots=0.12, scale=0.6, fine=30.0, bump=0.15, extra=None, metallic=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True
    t = m.node_tree; n, l = t.nodes, t.links; b = n["Principled BSDF"]
    b.inputs["Roughness"].default_value, b.inputs["Metallic"].default_value = rough, metallic
    pos = n.new("ShaderNodeNewGeometry").outputs["Position"]
    big, small = n.new("ShaderNodeTexNoise"), n.new("ShaderNodeTexNoise")
    big.inputs["Scale"].default_value, small.inputs["Scale"].default_value = scale, fine
    big.inputs["Detail"].default_value = small.inputs["Detail"].default_value = 6
    l.new(pos, big.inputs["Vector"]); l.new(pos, small.inputs["Vector"])
    add = n.new("ShaderNodeMath"); add.operation = "ADD"; l.new(big.outputs[0], add.inputs[0]); l.new(small.outputs[0], add.inputs[1])
    r = n.new("ShaderNodeMapRange"); l.new(add.outputs[0], r.inputs[0])
    r.inputs[1].default_value, r.inputs[2].default_value, r.inputs[3].default_value, r.inputs[4].default_value = 0.65, 1.35, 1 - spots * 1.6, 1 + spots
    mul = n.new("ShaderNodeVectorMath"); mul.operation = "SCALE"; mul.inputs[0].default_value = col; l.new(r.outputs[0], mul.inputs["Scale"])
    out = mul.outputs[0]
    if extra: out = extra(n, l, pos, out)
    l.new(out, b.inputs["Base Color"])
    bp = n.new("ShaderNodeBump"); bp.inputs["Strength"].default_value, bp.inputs["Distance"].default_value = bump, 0.02
    l.new(small.outputs[0], bp.inputs["Height"]); l.new(bp.outputs[0], b.inputs["Normal"])
    return m


def darker_where(make):
    def f(n, l, pos, c):
        fac = make(n, l, pos)
        mx = n.new("ShaderNodeMix"); mx.data_type = "RGBA"
        l.new(fac, mx.inputs[0]); l.new(c, mx.inputs[6]); mx.inputs[7].default_value = (0.07, 0.07, 0.07, 1)
        return mx.outputs[2]
    return f


def cracks(n, l, pos):
    v = n.new("ShaderNodeTexVoronoi"); v.feature = "DISTANCE_TO_EDGE"; v.inputs["Scale"].default_value = 0.22
    w = n.new("ShaderNodeTexNoise"); w.inputs["Scale"].default_value = 1.3; l.new(pos, w.inputs["Vector"])
    a = n.new("ShaderNodeVectorMath"); a.operation = "ADD"; l.new(pos, a.inputs[0]); l.new(w.outputs[1], a.inputs[1]); l.new(a.outputs[0], v.inputs["Vector"])
    r = n.new("ShaderNodeMapRange"); l.new(v.outputs[0], r.inputs[0])
    r.inputs[1].default_value, r.inputs[2].default_value, r.inputs[3].default_value, r.inputs[4].default_value = 0.0, 0.0022, 0.45, 0.0
    return r.outputs[0]


def bricks(n, l, pos):
    b = n.new("ShaderNodeTexBrick"); b.inputs["Scale"].default_value = 1.0
    for k, v in (("Mortar Size", 0.012), ("Brick Width", 0.4), ("Row Height", 0.2)): b.inputs[k].default_value = v
    l.new(pos, b.inputs["Vector"])
    r = n.new("ShaderNodeMapRange"); l.new(b.outputs[1], r.inputs[0]); r.inputs[3].default_value, r.inputs[4].default_value = 0.0, 0.35
    return r.outputs[0]


def rings(n, l, pos):
    w = n.new("ShaderNodeTexWave"); w.bands_direction = "Z"; w.inputs["Scale"].default_value = 2.2; w.inputs["Distortion"].default_value = 1.5
    l.new(pos, w.inputs["Vector"])
    r = n.new("ShaderNodeMapRange"); l.new(w.outputs[1], r.inputs[0]); r.inputs[1].default_value = 0.7; r.inputs[4].default_value = 0.55
    return r.outputs[0]


M = {
    "road": mat("road", (0.36, 0.36, 0.35), 0.95, 0.18, 0.5, 60, 0.35, darker_where(cracks)),
    "pave": mat("pave", (0.62, 0.36, 0.32), 0.9, 0.15, 0.7, 40, 0.2, darker_where(bricks)),
    "kerb": mat("kerb", (0.55, 0.54, 0.5), 0.9), "paint": mat("paint", (0.85, 0.85, 0.82), 0.7, 0.2, 3),
    "trunk": mat("trunk", (0.36, 0.31, 0.26), 0.95, 0.25, 2, 50, 0.6, darker_where(rings)),
    "leaf": mat("leaf", (0.09, 0.2, 0.045), 0.55, 0.5, 1.5, 6), "hedge": mat("hedge", (0.06, 0.16, 0.035), 0.7, 0.7, 6, 40, 1.0),
    "glass": mat("glass", (0.03, 0.045, 0.055), 0.05, 0.3, 0.8), "frame": mat("frame", (0.8, 0.8, 0.78), 0.5, 0.05),
    "rail": mat("rail", (0.82, 0.82, 0.8), 0.5, 0.05), "slab": mat("slab", (0.78, 0.76, 0.7), 0.85), "door": mat("door", (0.12, 0.3, 0.3), 0.5),
    "canvas": mat("canvas", (0.8, 0.72, 0.56), 0.9, 0.1), "wood": mat("wood", (0.33, 0.2, 0.1), 0.7), "tyre": mat("tyre", (0.03, 0.03, 0.03), 0.8),
    "red": mat("red", (0.6, 0.04, 0.05), 0.7), "letters": mat("letters", (0.9, 0.9, 0.86), 0.5, 0.03),
}
WALLS = [mat(f"wall{i}", c) for i, c in enumerate([(0.8, 0.42, 0.36), (0.85, 0.82, 0.74), (0.84, 0.7, 0.36), (0.48, 0.74, 0.58), (0.85, 0.58, 0.4), (0.5, 0.68, 0.8)])]
SIGNS = [mat(f"sign{i}", c, 0.5, 0.03) for i, c in enumerate([(0.75, 0.2, 0.08), (0.05, 0.3, 0.36), (0.1, 0.16, 0.4), (0.12, 0.35, 0.16)])]
CARS = [mat(f"car{i}", c, 0.25, 0.02, metallic=0.3, bump=0.0) for i, c in enumerate([(0.75, 0.75, 0.75), (0.05, 0.07, 0.14), (0.5, 0.5, 0.52), (0.35, 0.03, 0.03), (0.8, 0.78, 0.7)])]


# ------------------------------------------------------------ shapes
class Batch:
    """Many boxes in one object. Coordinates are local: along the front, out of it, up."""
    def __init__(self, o=(0, 0), along=(1, 0), out=(0, 1)):
        self.o, self.a, self.n, self.v, self.f, self.m, self.mats = o, along, out, [], [], [], []

    def p(self, u, v, z): return (self.o[0] + self.a[0] * u + self.n[0] * v, self.o[1] + self.a[1] * u + self.n[1] * v, z)

    def poly(self, pts, faces, mat):
        if mat not in self.mats: self.mats.append(mat)
        k = len(self.v); self.v += [self.p(*q) for q in pts]
        for f in faces: self.f.append([k + i for i in f]); self.m.append(self.mats.index(mat))

    def box(self, u0, u1, v0, v1, z0, z1, mat):
        self.poly([(u, v, z) for z in (z0, z1) for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))],
                  [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], mat)

    def done(self, name, number, smooth=False):
        me = bpy.data.meshes.new(name); me.from_pydata(self.v, [], self.f)
        for m in self.mats: me.materials.append(m)
        me.polygons.foreach_set("material_index", self.m)
        if smooth: me.polygons.foreach_set("use_smooth", [True] * len(self.f))
        import bmesh
        bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(me); bm.free()
        o = bpy.data.objects.new(name, me); o.pass_index = number; scene.collection.objects.link(o)
        return o


count = {k: 0 for k in KINDS}
def number(kind):
    count[kind] += 1
    return kind * 1000 + count[kind]


NAMES = ["LIME & SALT", "TIDE LAUNDRY", "CORAL BOOKS", "PELICAN CAFE", "SUNDIAL SHOES", "MANGO BAKERY", "HARBOR RADIO", "PALMETTO", "BLUE HERON", "KEY LENS CO"]


def text(s, at, size, along, out, m):
    c = bpy.data.curves.new(s, "FONT"); c.body, c.size, c.extrude, c.align_x, c.align_y = s, size, 0.02, "CENTER", "CENTER"
    c.materials.append(m); o = bpy.data.objects.new(s, c); scene.collection.objects.link(o)
    x, z = Vector((-along[0], -along[1], 0)) if along[0] * out[1] - along[1] * out[0] > 0 else Vector((along[0], along[1], 0)), Vector((out[0], out[1], 0))
    o.matrix_world = Matrix.Translation(at) @ Matrix((x, Vector((0, 0, 1)), z)).transposed().to_4x4()
    return o


def building(o, along, out, width, floors, name=None):
    """Its front lies on v = 0 and faces +v. Shop floor in one colour, flats above in another, set back a little."""
    low, high, sign = R.choice(WALLS), R.choice(WALLS), R.choice(SIGNS)
    G, FL, back = 4.3, 3.1, -14.0
    b = Batch(o, along, out); b.box(0, width, back, 0, 0, G, low); b.box(0, width, back, 0.12, G - 0.12, G + 0.35, M["slab"])
    b.box(0, width, back, -0.9, G + 0.35, G + 0.35 + floors * FL, high); b.box(-0.15, width + 0.15, back, -0.7, G + 0.35 + floors * FL, G + 0.7 + floors * FL, M["slab"])
    b.done("walls", number(2))
    w = Batch(o, along, out); k = max(1, round(width / 6)); step = width / k; at = R.randrange(k)
    for i in range(k):
        u0, u1 = i * step + 0.7, (i + 1) * step - 0.7
        w.box(u0 - 0.08, u1 + 0.08, 0, 0.05, 0.45, 3.15, M["frame"]); w.box(u0, u1, 0.03, 0.07, 0.55, 3.05, M["glass"])
        for q in (1 / 3, 2 / 3): w.box(u0 + (u1 - u0) * q - 0.04, u0 + (u1 - u0) * q + 0.04, 0.05, 0.1, 0.5, 3.1, M["frame"])
        if i == at: w.box((u0 + u1) / 2 - 0.6, (u0 + u1) / 2 + 0.6, 0.05, 0.14, 0.0, 2.45, M["door"]); w.box((u0 + u1) / 2 - 0.42, (u0 + u1) / 2 + 0.42, 0.12, 0.16, 0.9, 2.25, M["glass"])
    bal = Batch(o, along, out); n = max(2, round(width / 3.4)); s = width / n; odd = R.randrange(2)
    for f in range(floors):
        z = G + 0.35 + f * FL
        for i in range(n):
            u = (i + 0.5) * s
            if (i + odd) % 2:
                w.box(u - 0.62, u + 0.62, -0.9, -0.85, z + 0.85, z + 2.35, M["frame"]); w.box(u - 0.52, u + 0.52, -0.87, -0.83, z + 0.95, z + 2.25, M["glass"])
            else:
                w.box(u - 1.1, u + 1.1, -0.9, -0.85, z + 0.05, z + 2.4, M["frame"]); w.box(u - 1.0, u + 1.0, -0.87, -0.83, z + 0.12, z + 2.3, M["glass"])
                bal.box(u - 1.35, u + 1.35, -0.9, 0.35, z - 0.08, z + 0.06, M["slab"]); bal.box(u - 1.35, u + 1.35, 0.27, 0.33, z + 1.0, z + 1.06, M["rail"])
                for q in np.arange(-1.33, 1.34, 0.133): bal.box(u + q - 0.012, u + q + 0.012, 0.285, 0.315, z + 0.06, z + 1.0, M["rail"])
    # ends of the building that face a side street
    for u, d in ((0, -1), (width, 1)):
        for f in range(floors):
            for j in range(3):
                v, z = -3.2 - j * 4, G + 0.35 + f * FL
                w.box(*sorted((u, u + d * 0.04)), v - 0.6, v + 0.6, z + 0.9, z + 2.3, M["glass"])
    w.done("windows", number(8)); bal.done("balconies", number(9))
    g = Batch(o, along, out); g.box(width * 0.12, width * 0.88, 0.1, 0.22, 3.35, 4.05, sign); no = number(5); g.done("sign", no)
    c = Vector(g.p(width / 2, 0.24, 3.7)); name = name or R.choice(NAMES)
    text(name, c, min(0.62, width * 0.7 / (0.62 * len(name)) if name else 0.6), along, out, M["letters"]).pass_index = no


def crown(seed):
    r = random.Random(seed); b = Batch()
    for k in range(22):
        az, up = k * 2.39996 + r.uniform(-0.2, 0.2), math.radians(75 - 95 * (k / 21) + r.uniform(-6, 6)); L = r.uniform(2.3, 3.0)
        c, s, pts, p, a = math.cos(az), math.sin(az), [], Vector((0, 0, 0)), up
        for i in range(19):
            pts.append(p.copy()); p = p + Vector((math.cos(a) * c, math.cos(a) * s, math.sin(a))) * (L / 18); a -= math.radians(4.2 + 0.25 * i)
        side = Vector((-s, c, 0))
        for i in range(18):
            t, q, d = i / 17, pts[i], (pts[i + 1] - pts[i])
            for half in (0.0, 0.5):
                q2, ln = q + d * half, 0.75 * math.sin(math.pi * min(1, 0.12 + 0.86 * (t + half / 17)))
                for sg in (-1, 1):
                    tip = q2 + side * sg * ln * 0.8 + d.normalized() * ln * 0.45 + Vector((0, 0, -ln * r.uniform(0.25, 0.5)))
                    e = d.normalized() * 0.035
                    b.poly([tuple(q2 - e), tuple(q2 + e), tuple(tip)], [(0, 1, 2)], M["leaf"])
            b.poly([tuple(q - side * 0.02), tuple(q + side * 0.02), tuple(pts[i + 1])], [(0, 1, 2)], M["leaf"])
    o = b.done(f"crown{seed}", 0); me = o.data; bpy.data.objects.remove(o); return me


CROWNS = [crown(s) for s in range(4)]


def palm(x, y):
    h, no, lean, az = R.uniform(6.5, 9.5), count[3] + 1, math.radians(R.uniform(0, 2.0)), R.uniform(0, 6.28)
    count[3] += 1; count[4] += 1
    b, N, K = Batch(), 14, 22; pts = []
    for i in range(K + 1):
        z = h * i / K; rad = 0.17 + 0.1 * math.exp(-z / 0.5) - 0.05 * z / h; off = math.tan(lean) * z
        pts += [(x + math.cos(az) * off + rad * math.cos(6.28318 * j / N), y + math.sin(az) * off + rad * math.sin(6.28318 * j / N), z) for j in range(N)]
    b.poly(pts, [(i * N + j, i * N + (j + 1) % N, (i + 1) * N + (j + 1) % N, (i + 1) * N + j) for i in range(K) for j in range(N)], M["trunk"]); b.done("trunk", 3000 + no, True)
    o = bpy.data.objects.new("crown", R.choice(CROWNS)); o.location = (x + math.cos(az) * math.tan(lean) * h, y + math.sin(az) * math.tan(lean) * h, h - 0.05)
    o.rotation_euler = (0, 0, R.uniform(0, 6.28)); o.scale = [R.uniform(0.9, 1.15)] * 3; o.pass_index = 4000 + no; scene.collection.objects.link(o)


def car(x, y, way):
    no, paint, b = number(6), R.choice(CARS), Batch((x, y), (way, 0), (0, 1)); W = 0.86
    low = [(-2.1, 0.35), (-2.12, 0.75), (-1.95, 0.92), (-1.1, 0.98), (1.25, 0.98), (2.0, 0.9), (2.12, 0.7), (2.1, 0.35)]
    top = [(-0.95, 0.97), (-0.25, 1.45), (1.05, 1.47), (1.85, 0.97)]
    for prof, w0, w1, m in ((low, W, W, paint), (top, W - 0.06, W - 0.2, M["glass"])):
        n = len(prof); wide = lambda z, i: w0 if m is paint or prof[i][1] < 1.2 else w1
        pts = [(u, sg * wide(z, i), z) for sg in (-1, 1) for i, (u, z) in enumerate(prof)]
        b.poly(pts, [tuple(range(n)), tuple(range(n, 2 * n))] + [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], m)
    b.box(-0.27, 1.07, -W + 0.2, W - 0.2, 1.445, 1.5, paint)
    for u, m in ((-2.13, M["letters"]), (2.12, M["red"])):
        for v in (-0.62, 0.62): b.box(u - 0.02, u + 0.03, v - 0.16, v + 0.16, 0.66, 0.8, m)
    for u in (-1.32, 1.32):
        for v in (-W + 0.1, W - 0.1):
            ring = [(u + 0.33 * math.cos(6.28318 * j / 20), 0.33 + 0.33 * math.sin(6.28318 * j / 20)) for j in range(20)]
            b.poly([(p, v + s, z) for s in (-0.11, 0.11) for p, z in ring], [tuple(range(20)), tuple(range(20, 40))] + [(j, (j + 1) % 20, 20 + (j + 1) % 20, 20 + j) for j in range(20)], M["tyre"])
    o = b.done("car", no); bv = o.modifiers.new("b", "BEVEL"); bv.width, bv.segments, bv.angle_limit = 0.04, 2, 0.6


def terrace(x, y):
    b = Batch(); b.box(x - 0.025, x + 0.025, y - 0.025, y + 0.025, 0.12, 2.6, M["wood"])
    rim = [(x + 1.55 * math.cos(math.pi * j / 4 + 0.39), y + 1.55 * math.sin(math.pi * j / 4 + 0.39), 2.15) for j in range(8)]
    b.poly(rim + [(x, y, 2.75)], [(j, (j + 1) % 8, 8) for j in range(8)], M["canvas"])
    for dx, dy in ((-0.9, 0.5), (0.9, -0.4)):
        cx, cy = x + dx, y + dy; b.box(cx - 0.35, cx + 0.35, cy - 0.35, cy + 0.35, 0.84, 0.88, M["wood"]); b.box(cx - 0.03, cx + 0.03, cy - 0.03, cy + 0.03, 0.12, 0.85, M["wood"])
        for e in (-0.65, 0.65): b.box(cx + e - 0.2, cx + e + 0.2, cy - 0.2, cy + 0.2, 0.55, 0.59, M["wood"]); b.box(cx + e * 1.3 - 0.02, cx + e * 1.3 + 0.02, cy - 0.2, cy + 0.2, 0.12, 1.0, M["wood"])
    b.done("terrace", number(7))


def hedge(x0, x1, y):
    b, no = Batch(), number(7); nx = int((x1 - x0) / 0.08)
    for _ in range(int((x1 - x0) * 900)):
        u, v, z = R.uniform(x0, x1), R.gauss(0, 0.2), R.uniform(0.15, 0.85); s = R.uniform(0.03, 0.06); c = Vector((u, y + max(-0.38, min(0.38, v)), z))
        a, e = Vector((R.gauss(0, 1), R.gauss(0, 1), R.gauss(0, 1))).normalized() * s, Vector((R.gauss(0, 1), R.gauss(0, 1), R.gauss(0, 1))).normalized() * s
        b.poly([tuple(c - a), tuple(c + e), tuple(c + a), tuple(c - e)], [(0, 1, 2, 3)], M["red"] if R.random() < 0.06 else M["hedge"])
    b.box(x0, x1, y - 0.3, y + 0.3, 0.12, 0.75, M["hedge"]); b.done("hedge", no)


# ------------------------------------------------------------ the street: 14 m of road, 5 m of pavement each side, a side street at x = -24 to -10
S0, S1, FAR = -24.0, -10.0, 170.0
g = Batch(); g.box(-FAR, FAR, -7, 7, -0.3, 0, M["road"]); g.box(S0 + 2, S1 - 2, -FAR, FAR, -0.3, -0.001, M["road"])
for y in (-1, 1):
    for x0, x1 in ((-FAR, S0 + 2), (S1 - 2, FAR)):
        y0, y1 = sorted((y * 7.18, y * 13)); g.box(x0, x1, y0, y1, -0.3, 0.12, M["pave"]); y0, y1 = sorted((y * 7, y * 7.18)); g.box(x0, x1, y0, y1, -0.3, 0.13, M["kerb"])
    for x0, x1 in ((S0, S0 + 2), (S1 - 2, S1)):
        y0, y1 = sorted((y * 13, y * FAR)); g.box(x0, x1, y0, y1, -0.3, 0.12, M["pave"])
for x in np.arange(-FAR, FAR, 6):
    if not S0 < x < S1: g.box(x, x + 2.4, 1.44, 1.56, 0, 0.004, M["paint"])
g.box(-FAR * 3, FAR * 3, -FAR * 3, FAR * 3, -0.5, -0.32, M["road"]); g.done("ground", 1001)

for y in (-1, 1):
    for start, way in ((S1, 1), (S0, -1)):
        x = start; first = True
        while abs(x) < 150:
            w = R.uniform(13, 21); o = (x if way > 0 else x - w, y * 12.0)
            building(o, (1, 0), (0, -y), w, R.randrange(4, 9), "SOLANO HARDWARE" if first and way > 0 and y > 0 else None); x += way * w; first = False
    for side, out in ((S1, -1), (S0, 1)):                                  # down the side street
        v = 27.0
        while v < 130: w = R.uniform(13, 20); building((side, y * v if y > 0 else y * v - w), (0, 1), (out, 0), w, R.randrange(4, 8)); v += w + 0.5
    for i, x in enumerate(np.arange(-146, 150, 8.2)):
        if not S0 - 1 < x < S1 + 1: palm(x + R.uniform(-0.5, 0.5), y * 8.1)
    for x in np.arange(-140, 140, 5.6):
        if not S0 - 4 < x < S1 + 4 and R.random() < 0.72: car(x + R.uniform(-0.3, 0.3), y * 5.85, 1 if y < 0 else -1)
    for x in np.arange(-60, 80, 7.3):
        if not S0 - 2 < x < S1 + 2 and R.random() < 0.6: terrace(x, y * 10.0)
    for x in (-8, 6, 21, 40, -40): hedge(x + (3 if y > 0 else 0), x + (3 if y > 0 else 0) + 4.5, y * 8.9)

# ------------------------------------------------------------ light
sun = bpy.data.lights.new("sun", "SUN"); sun.energy, sun.angle, sun.color = 4.2, 0.0093, (1, 0.95, 0.87)
so = bpy.data.objects.new("sun", sun); so.rotation_euler = (math.radians(34), 0, math.radians(112)); scene.collection.objects.link(so)
w = bpy.data.worlds.new("sky"); scene.world = w; w.use_nodes = True; n, l = w.node_tree.nodes, w.node_tree.links
bg = n["Background"]; tc = n.new("ShaderNodeTexCoord").outputs["Generated"]; sep = n.new("ShaderNodeSeparateXYZ"); l.new(tc, sep.inputs[0])
ramp = n.new("ShaderNodeValToRGB"); l.new(sep.outputs[2], ramp.inputs[0]); e = ramp.color_ramp.elements
e[0].position, e[0].color, e[1].position, e[1].color = 0.0, (0.5, 0.66, 0.85, 1), 0.7, (0.06, 0.19, 0.55, 1)
up = n.new("ShaderNodeMath"); up.operation = "ADD"; up.inputs[1].default_value = 0.18; l.new(sep.outputs[2], up.inputs[0])
inv = n.new("ShaderNodeMath"); inv.operation = "DIVIDE"; inv.inputs[0].default_value = 1; l.new(up.outputs[0], inv.inputs[1])
pr = n.new("ShaderNodeVectorMath"); pr.operation = "SCALE"; l.new(tc, pr.inputs[0]); l.new(inv.outputs[0], pr.inputs["Scale"])
cl = n.new("ShaderNodeTexNoise"); cl.inputs["Scale"].default_value, cl.inputs["Detail"].default_value, cl.inputs["Roughness"].default_value = 1.1, 9, 0.55; l.new(pr.outputs[0], cl.inputs["Vector"])
cr = n.new("ShaderNodeMapRange"); l.new(cl.outputs[0], cr.inputs[0]); cr.inputs[1].default_value, cr.inputs[2].default_value = 0.53, 0.66
mx = n.new("ShaderNodeMix"); mx.data_type = "RGBA"; l.new(cr.outputs[0], mx.inputs[0]); l.new(ramp.outputs[0], mx.inputs[6]); mx.inputs[7].default_value = (0.95, 0.95, 0.97, 1)
l.new(mx.outputs[2], bg.inputs[0]); bg.inputs[1].default_value = 0.95

# ------------------------------------------------------------ camera and rendering, on the processor: the graphics card belongs to the sprint
cam = bpy.data.cameras.new("cam"); cam.type = "PANO"; co = bpy.data.objects.new("cam", cam); scene.collection.objects.link(co); scene.camera = co
def pano(tall):
    for holder in (cam, getattr(cam, "cycles", None)):
        if holder is not None and hasattr(holder, "panorama_type"):
            holder.panorama_type = "EQUIRECTANGULAR"; holder.latitude_min, holder.latitude_max = -math.radians(tall / 2), math.radians(tall / 2)
            holder.longitude_min, holder.longitude_max = -math.pi, math.pi; return
    raise SystemExit("no panorama camera in this Blender")
co.rotation_euler = (math.radians(90), 0, math.radians(-90)); cam.clip_end = 5000; cam.clip_start = 0.02
scene.render.engine = "CYCLES"; scene.cycles.device = "CPU"; scene.cycles.use_denoising = True; scene.cycles.max_bounces = 5; scene.cycles.use_adaptive_sampling = True
scene.render.threads_mode, scene.render.threads = "FIXED", 24
scene.view_settings.view_transform = "AgX"; scene.view_settings.exposure = 0.35
try: scene.view_settings.look = "AgX - Medium High Contrast"
except TypeError: pass
vl = bpy.context.view_layer; vl.use_pass_z = True; vl.use_pass_object_index = True
r = scene.render; r.resolution_percentage = 100; r.use_persistent_data = True


def shot(x, width, samples, tall, path, layers):
    pano(tall); co.location = (x, 0, 1.65); r.resolution_x, r.resolution_y = width, round(width * tall / 360); scene.cycles.samples = samples
    s = r.image_settings
    if layers:
        if hasattr(s, "media_type"): s.media_type = "MULTI_LAYER_IMAGE"
        s.file_format = "OPEN_EXR_MULTILAYER"; s.color_depth = "32"; r.filepath = path + ".exr"; bpy.ops.render.render(write_still=True)
        import OpenImageIO as oiio
        f = oiio.ImageInput.open(path + ".exr"); found = {}
        while True:
            sp = f.spec()
            for i, c in enumerate(sp.channelnames): found[c] = (f.current_subimage(), i)
            if not f.seek_subimage(f.current_subimage() + 1, 0): break
        def ch(end):
            sub, i = next(v for k, v in found.items() if k.endswith(end)); return np.asarray(f.read_image(sub, 0, i, i + 1, "float")).reshape(r.resolution_y, r.resolution_x)
        z, ident = next((ch(e) for e in ("Depth.Z", "Depth.V") if any(k.endswith(e) for k in found)), None), ch(next(e for e in ("IndexOB.X", "Object Index.X", "Index.X", "IndexOB.V", "Object Index.V") if any(k.endswith(e) for k in found)))
        f.close(); os.remove(path + ".exr"); np.savez_compressed(path + ".npz", dist=np.where(z > 4000, np.inf, z).astype(np.float32), ident=np.round(ident).astype(np.int32), pos=np.array([x, 0, 1.65]), tall=tall, heading=0.0)
        if hasattr(s, "media_type"): s.media_type = "IMAGE"
        s.file_format = "PNG"; s.color_mode = "RGB"; s.color_depth = "8"; bpy.data.images["Render Result"].save_render(path + ".png")
    else:
        if hasattr(s, "media_type"): s.media_type = "IMAGE"
        s.file_format, s.quality, s.color_mode = "JPEG", 93, "RGB"; r.filepath = path + ".jpg"; bpy.ops.render.render(write_still=True)


if MODE == "spots":
    W, N = int(argv[3]) if len(argv) > 3 else 2880, int(argv[4]) if len(argv) > 4 else 48
    for x in argv[2].split(","): shot(float(x), W, N, 120.0, f"{OUT}/spot_{float(x):05.1f}", True); print("SPOT", x, flush=True)
elif MODE == "video":
    metres, fps, W = float(argv[2]), int(argv[3]), int(argv[4]); N = int(metres / 1.4 * fps) + 1; os.makedirs(f"{OUT}/walk", exist_ok=True)
    vl.use_pass_z = vl.use_pass_object_index = False
    for i in range(N):
        p = f"{OUT}/walk/{i:04d}"
        if not os.path.exists(p + ".jpg"): shot(i * 1.4 / fps, W, 16, 180.0, p, False)
        print("FRAME", i + 1, "of", N, flush=True)
