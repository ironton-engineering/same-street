"""Simulated streets in Blender, each modelled after a real walking video, where every distance is known. They measure the engine and are never part of the game.

blender -b --factory-startup -P sim/scenes.py -- <scene> spots 0,4,8 [width 2880] [samples 24]   true pictures, distances and object numbers
blender -b --factory-startup -P sim/scenes.py -- <scene> video 16 12 2880 [samples 6]             360 walk: metres, frames per second, width. The denoiser does the rest: 12 samples look like 160
blender -b --factory-startup -P sim/scenes.py -- <scene> photo <yaw,yaw> <file_%d.jpg> [x 0] [width 960]   ordinary camera views, to hold next to the real video

deira     dubai_naif_00179: a sunny shopping street seen from its pavement. Shops an arm's length to the left, cars, plaster blocks.
bristol   bristol_00268: a wide paved shopping street under a grey sky. Stone blocks with window strips, a long canopy, poles, autumn trees.
shanghai  shanghai_00179: plane trees along a road, sun through leaves, a brick front close by. Trunks that really do lean.

Layout as in the engine: the street runs along +x, the camera walks on it at y = 0, 1.65 m up; panoramas are 360 x 120 degrees, middle = heading 0.
Object numbers: kind * 1000 + which one. Materials, skies and trees: polyhaven.com, CC0 (sim/fetch.py). Buildings, cars and signs are made here, names are invented.
"""
import math, os, random, sys
import bpy
import numpy as np
from mathutils import Matrix, Vector

KINDS = {1: "ground", 2: "wall", 3: "trunk or pole", 4: "crown", 5: "sign", 6: "car", 7: "street furniture", 8: "window", 9: "balcony", 10: "inside a shop"}
HERE = os.path.dirname(os.path.abspath(__file__)); AS = HERE + "/out/assets"
argv = sys.argv[sys.argv.index("--") + 1:]; NAME, MODE = argv[0], argv[1]; OUT = f"{HERE}/out/{NAME}"; os.makedirs(OUT, exist_ok=True)
R = random.Random({"deira": 11, "bristol": 5, "shanghai": 23}[NAME])
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
scene = bpy.context.scene


# ------------------------------------------------------------ materials
def nodes(name):
    m = bpy.data.materials.new(name); m.use_nodes = True; t = m.node_tree
    return m, t.nodes, t.links, t.nodes["Principled BSDF"]


def pic(n, l, path, metres, turn=0.0, data=False):
    t = n.new("ShaderNodeTexImage"); t.image = bpy.data.images.load(path, check_existing=True); t.projection, t.projection_blend = "BOX", 0.15
    if data: t.image.colorspace_settings.name = "Non-Color"
    mp = n.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (1 / metres,) * 3; mp.inputs["Rotation"].default_value = (0, 0, turn)
    l.new(n.new("ShaderNodeNewGeometry").outputs["Position"], mp.inputs[0]); l.new(mp.outputs[0], t.inputs[0]); return t


def scan(tex, metres, tint=None, bump=0.35, turn=0.0, gloss=1.0, dirt=0.25, wall=False):
    """A photographed surface, tinted if asked, with stains some metres wide so that it does not repeat."""
    m, n, l, b = nodes(tex); d = pic(n, l, f"{AS}/{tex}/diff.jpg", metres, turn); c = d.outputs[0]
    if tint:
        x = n.new("ShaderNodeMix"); x.data_type, x.blend_type = "RGBA", "MULTIPLY"; x.inputs[0].default_value = 1; l.new(c, x.inputs[6]); x.inputs[7].default_value = (*tint, 1); c = x.outputs[2]
    no = n.new("ShaderNodeTexNoise"); no.inputs["Scale"].default_value, no.inputs["Detail"].default_value = 0.35, 8; l.new(n.new("ShaderNodeNewGeometry").outputs["Position"], no.inputs["Vector"])
    r = n.new("ShaderNodeMapRange"); l.new(no.outputs[0], r.inputs[0]); r.inputs[1].default_value, r.inputs[2].default_value, r.inputs[3].default_value, r.inputs[4].default_value = 0.35, 0.65, 1 - dirt, 1 + dirt * 0.3
    shade = r.outputs[0]
    if wall:                                                                                              # streaks that run down, and splashed dirt just above the pavement
        pos = n.new("ShaderNodeNewGeometry").outputs["Position"]; mp = n.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (3.2, 3.2, 0.11); l.new(pos, mp.inputs[0]); st = n.new("ShaderNodeTexNoise"); st.inputs["Scale"].default_value, st.inputs["Detail"].default_value = 1.0, 6; l.new(mp.outputs[0], st.inputs["Vector"])
        a = n.new("ShaderNodeMapRange"); l.new(st.outputs[0], a.inputs[0]); a.inputs[1].default_value, a.inputs[2].default_value, a.inputs[3].default_value, a.inputs[4].default_value = 0.36, 0.52, 0.8, 1.0
        z = n.new("ShaderNodeSeparateXYZ"); l.new(pos, z.inputs[0]); e = n.new("ShaderNodeMath"); e.operation = "MULTIPLY_ADD"; l.new(st.outputs[0], e.inputs[0]); e.inputs[1].default_value = -0.9; l.new(z.outputs[2], e.inputs[2])
        g = n.new("ShaderNodeMapRange"); l.new(e.outputs[0], g.inputs[0]); g.inputs[1].default_value, g.inputs[2].default_value, g.inputs[3].default_value, g.inputs[4].default_value = -0.45, 0.35, 0.5, 1.0
        for q in (a, g): k = n.new("ShaderNodeMath"); k.operation = "MULTIPLY"; l.new(shade, k.inputs[0]); l.new(q.outputs[0], k.inputs[1]); shade = k.outputs[0]
    s = n.new("ShaderNodeVectorMath"); s.operation = "SCALE"; l.new(c, s.inputs[0]); l.new(shade, s.inputs["Scale"]); l.new(s.outputs[0], b.inputs["Base Color"])
    ro = n.new("ShaderNodeMath"); ro.operation = "MULTIPLY"; ro.inputs[1].default_value = gloss; l.new(pic(n, l, f"{AS}/{tex}/rough.jpg", metres, turn, True).outputs[0], ro.inputs[0]); l.new(ro.outputs[0], b.inputs["Roughness"])
    bp = n.new("ShaderNodeBump"); bp.inputs["Strength"].default_value, bp.inputs["Distance"].default_value = bump, 0.012 * metres / 2; l.new(d.outputs[0], bp.inputs["Height"]); l.new(bp.outputs[0], b.inputs["Normal"])
    return m


def plain(name, col, rough=0.6, metal=0.0, glow=0.0, coat=0.0, wear=0.12):
    m, n, l, b = nodes(name); b.inputs["Roughness"].default_value, b.inputs["Metallic"].default_value = rough, metal
    no = n.new("ShaderNodeTexNoise"); no.inputs["Scale"].default_value, no.inputs["Detail"].default_value = 3.0, 8; l.new(n.new("ShaderNodeNewGeometry").outputs["Position"], no.inputs["Vector"])
    r = n.new("ShaderNodeMapRange"); l.new(no.outputs[0], r.inputs[0]); r.inputs[1].default_value, r.inputs[2].default_value, r.inputs[3].default_value, r.inputs[4].default_value = 0.3, 0.7, 1 - wear, 1 + wear
    s = n.new("ShaderNodeVectorMath"); s.operation = "SCALE"; s.inputs[0].default_value = col; l.new(r.outputs[0], s.inputs["Scale"]); l.new(s.outputs[0], b.inputs["Base Color"])
    if glow: b.inputs["Emission Color"].default_value, b.inputs["Emission Strength"].default_value = (*col, 1), glow
    if coat: b.inputs["Coat Weight"].default_value, b.inputs["Coat Roughness"].default_value = coat, 0.03
    return m


def wavy(m, size=0.9, much=0.05):
    """Old glass: the street bends a little in it."""
    n, l = m.node_tree.nodes, m.node_tree.links; no = n.new("ShaderNodeTexNoise"); no.inputs["Scale"].default_value = size; l.new(n.new("ShaderNodeNewGeometry").outputs["Position"], no.inputs["Vector"]); bp = n.new("ShaderNodeBump"); bp.inputs["Strength"].default_value, bp.inputs["Distance"].default_value = much, 0.3; l.new(no.outputs[0], bp.inputs["Height"])
    for q in n:
        if q.type in ("BSDF_PRINCIPLED", "BSDF_ANISOTROPIC", "BSDF_GLOSSY"): l.new(bp.outputs[0], q.inputs["Normal"])
    return m


def worn(name, col):
    """Road paint, rubbed through to the asphalt in places."""
    m, n, l, b = nodes(name); b.inputs["Base Color"].default_value = (*col, 1); b.inputs["Roughness"].default_value = 0.7; no = n.new("ShaderNodeTexNoise"); no.inputs["Scale"].default_value, no.inputs["Detail"].default_value, no.inputs["Roughness"].default_value = 5, 12, 0.75; l.new(n.new("ShaderNodeNewGeometry").outputs["Position"], no.inputs["Vector"])
    r = n.new("ShaderNodeMapRange"); l.new(no.outputs[0], r.inputs[0]); r.inputs[1].default_value, r.inputs[2].default_value, r.inputs[3].default_value, r.inputs[4].default_value = 0.42, 0.56, 0.15, 0.95; l.new(r.outputs[0], b.inputs["Alpha"]); return m


def pane():
    """Shop glass: one sees in, and the street is mirrored in it."""
    m, n, l, b = nodes("pane"); n.remove(b); f = n.new("ShaderNodeFresnel"); k = n.new("ShaderNodeMapRange"); k.inputs[3].default_value, k.inputs[4].default_value = 1.6, 1 / 1.6; l.new(n.new("ShaderNodeNewGeometry").outputs["Backfacing"], k.inputs[0]); l.new(k.outputs[0], f.inputs[0]); t, g, x = n.new("ShaderNodeBsdfTransparent"), n.new("ShaderNodeBsdfAnisotropic"), n.new("ShaderNodeMixShader")
    t.inputs[0].default_value = (0.82, 0.86, 0.85, 1); g.inputs["Roughness"].default_value = 0.01; l.new(f.outputs[0], x.inputs[0]); l.new(t.outputs[0], x.inputs[1]); l.new(g.outputs[0], x.inputs[2]); l.new(x.outputs[0], n["Material Output"].inputs[0]); return m


def leaf(name, col):
    m, n, l, b = nodes(name); b.inputs["Roughness"].default_value = 0.45; i = n.new("ShaderNodeObjectInfo"); h = n.new("ShaderNodeHueSaturation"); h.inputs["Color"].default_value = (*col, 1)
    r = n.new("ShaderNodeMapRange"); l.new(i.outputs["Random"], r.inputs[0]); r.inputs[3].default_value, r.inputs[4].default_value = 0.75, 1.25; l.new(r.outputs[0], h.inputs["Value"]); l.new(h.outputs[0], b.inputs["Base Color"])
    b.inputs["Transmission Weight"].default_value = 0.0; t, x = n.new("ShaderNodeBsdfTranslucent"), n.new("ShaderNodeMixShader"); l.new(h.outputs[0], t.inputs[0]); x.inputs[0].default_value = 0.3
    l.new(b.outputs[0], x.inputs[1]); l.new(t.outputs[0], x.inputs[2]); l.new(x.outputs[0], n["Material Output"].inputs[0]); return m


PANE, DARK, FRAME = wavy(pane(), 0.7, 0.03), wavy(plain("dark glass", (0.025, 0.035, 0.04), 0.04, wear=0.4)), plain("frame", (0.7, 0.7, 0.68), 0.4)
BLACK, STEEL, WHITE = plain("black", (0.02, 0.02, 0.022), 0.4), plain("steel", (0.45, 0.46, 0.47), 0.35, 0.9), plain("white", (0.8, 0.8, 0.77), 0.5)
CURTAIN = [plain(f"curtain{i}", c, 0.9) for i, c in enumerate([(0.5, 0.47, 0.4), (0.3, 0.33, 0.36), (0.55, 0.5, 0.45)])]
RUBBER, CHROME = plain("tyre", (0.02, 0.02, 0.02), 0.85), plain("rim", (0.55, 0.55, 0.57), 0.25, 1.0)
COLOUR = PAINT = [(0.72, 0.72, 0.71), (0.72, 0.72, 0.71), (0.42, 0.43, 0.44), (0.012, 0.013, 0.016), (0.012, 0.013, 0.016), (0.11, 0.115, 0.12), (0.02, 0.035, 0.09), (0.26, 0.012, 0.015), (0.36, 0.33, 0.27)]
GOODS = [plain(f"goods{i}", c, 0.6) for i, c in enumerate([(0.55, 0.52, 0.46), (0.3, 0.2, 0.12), (0.08, 0.08, 0.09), (0.45, 0.06, 0.05), (0.1, 0.16, 0.3), (0.62, 0.6, 0.57), (0.2, 0.27, 0.16), (0.5, 0.33, 0.12), (0.34, 0.33, 0.32), (0.6, 0.45, 0.35), (0.16, 0.09, 0.06), (0.35, 0.42, 0.46)])]
LAMP, LAMPRED = plain("lamp", (1, 0.93, 0.82), glow=16.0), plain("rear light", (0.5, 0.01, 0.01), 0.2)
SIGNBACK = [plain(f"board{i}", c, 0.4, wear=0.05) for i, c in enumerate([(0.03, 0.1, 0.4), (0.45, 0.02, 0.03), (0.02, 0.02, 0.02), (0.42, 0.33, 0.08), (0.02, 0.2, 0.12), (0.75, 0.74, 0.7), (0.5, 0.18, 0.02)])]
LINE, SOIL, IRON = worn("line", (0.75, 0.75, 0.72)), plain("soil", (0.055, 0.04, 0.028), 0.95, wear=0.5), plain("cast iron", (0.05, 0.048, 0.045), 0.55, 0.6, wear=0.5)
LETTER = {True: plain("letters", (0.9, 0.9, 0.86), glow=0.4), False: plain("dark letters", (0.03, 0.03, 0.04))}


# ------------------------------------------------------------ shapes
class Batch:
    """Many faces in one object. Local coordinates: along the front, out of it, up."""
    def __init__(self, o=(0, 0), along=(1, 0), out=(0, 1)): self.o, self.a, self.n, self.v, self.f, self.m, self.mats = o, along, out, [], [], [], []
    def p(self, u, v, z): return (self.o[0] + self.a[0] * u + self.n[0] * v, self.o[1] + self.a[1] * u + self.n[1] * v, z)

    def poly(self, pts, faces, mat):
        if mat not in self.mats: self.mats.append(mat)
        k, i = len(self.v), self.mats.index(mat); self.v += [self.p(*q) for q in pts]; self.f += [[k + j for j in f] for f in faces]; self.m += [i] * len(faces)

    def box(self, u0, u1, v0, v1, z0, z1, mat):
        self.poly([(u, v, z) for z in (z0, z1) for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))], [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], mat)

    def rod(self, u, v, z0, z1, r0, r1, mat, n=12):
        self.poly([(u + r * math.cos(6.28318 * j / n), v + r * math.sin(6.28318 * j / n), z) for z, r in ((z0, r0), (z1, r1)) for j in range(n)], [(j, (j + 1) % n, n + (j + 1) % n, n + j) for j in range(n)] + [tuple(range(n, 2 * n))], mat)

    def done(self, name, number, smooth=False, bevel=0.0):
        if not self.f: return None
        import bmesh
        me = bpy.data.meshes.new(name); me.from_pydata(self.v, [], self.f)
        for m in self.mats: me.materials.append(m)
        me.polygons.foreach_set("material_index", self.m); bm = bmesh.new(); bm.from_mesh(me)
        if smooth: bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(me); bm.free()
        if smooth: me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        o = bpy.data.objects.new(name, me); o.pass_index = number; scene.collection.objects.link(o)
        if bevel: b = o.modifiers.new("b", "BEVEL"); b.width, b.segments, b.limit_method = bevel, 2, "ANGLE"
        return o


count = {k: 0 for k in KINDS}
def number(kind): count[kind] += 1; return kind * 1000 + count[kind]


NAMES = "SOLANO HARDWARE,TIDE LAUNDRY,CORAL BOOKS,PELICAN CAFE,SUNDIAL SHOES,MANGO BAKERY,HARBOR RADIO,PALMETTO TAILOR,BLUE HERON,KEY LENS CO,ORBIT PHONES,MARLOW & FINCH,SILVER THREAD,NORTH QUAY TEA,LAMPLIGHT,CEDAR GOLD".split(",")
FONTS = [bpy.data.fonts.load(p) for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Bold.ttf") if os.path.exists(p)]


def text(s, at, size, along, out, m, no):
    c = bpy.data.curves.new(s, "FONT"); c.body, c.size, c.extrude, c.align_x, c.align_y = s, size, 0.03, "CENTER", "CENTER"
    if FONTS: c.font = R.choice(FONTS)
    c.materials.append(m); o = bpy.data.objects.new(s, c); scene.collection.objects.link(o); z = Vector((out[0], out[1], 0)); o.matrix_world = Matrix.Translation(at) @ Matrix((Vector((0, 0, 1)).cross(z), Vector((0, 0, 1)), z)).transposed().to_4x4(); o.pass_index = no


# ------------------------------------------------------------ buildings
def building(o, along, out, width, floors, low, high, style, name=None):
    """Front on v = 0, facing +v. style: strips (tall window strips and panels), balconies, windows; canopy: a long roof over the pavement; ac: air conditioners."""
    G, FL, D = style.get("ground", 4.2), style.get("floor", 3.1), 14.0; top = G + floors * FL; trim = style["trim"]; b, w, inn, x = (Batch(o, along, out) for _ in range(4))
    k = max(1, round(width / style.get("bay", 5.5))); s = width / k; door = R.randrange(k)
    b.box(0, width, -D, -6.0, 0, G, high)                                                               # shop floor: posts, a beam, and rooms behind real glass
    for i in range(k + 1): u = i * s; b.box(max(0, u - 0.35), min(width, u + 0.35), -6.0, 0, 0, G, low)
    b.box(0, width, -6.0, 0, 3.15, G, low); b.box(0, width, -0.02, 0.1, G - 0.18, G, trim)
    for i in range(k):
        u0, u1 = i * s + 0.35, (i + 1) * s - 0.35; b.box(u0, u1, -0.25, -0.02, 0, 0.38, low); w.poly([(u0, -0.15, 0.38), (u1, -0.15, 0.38), (u1, -0.15, 3.15), (u0, -0.15, 3.15)], [(0, 1, 2, 3)], PANE)
        for q in [u0, u1 - 0.06] + [u0 + (u1 - u0) * j / 3 for j in (1, 2)]: w.box(q, q + 0.06, -0.2, -0.1, 0.38, 3.15, style["frame"])
        w.box(u0, u1, -0.2, -0.1, 2.5, 2.56, style["frame"])
        if i == door: c = (u0 + u1) / 2; w.box(c - 0.55, c + 0.55, -0.14, -0.06, 0.02, 2.5, style["frame"]); w.box(c - 0.45, c + 0.45, -0.07, -0.05, 0.12, 2.4, DARK); w.box(c + 0.3, c + 0.34, -0.05, 0.02, 0.8, 1.4, STEEL)
        inn.box(u0, u1, -5.95, -5.9, 0, 3.15, CURTAIN[2]); inn.box(u0, u1, -5.95, -0.3, 0.0, 0.05, CURTAIN[0]); inn.box(u0 + 0.5, u1 - 0.5, -3.4, -3.1, 3.08, 3.12, LAMP); inn.box(u0 + 0.5, u1 - 0.5, -1.4, -1.25, 3.08, 3.12, LAMP)
        for v in (-1.0, -5.5):
            for z in (0.5, 1.05, 1.6, 2.15):
                if v > -2 and z > R.choice((0.6, 1.2, 2.3)): continue
                inn.box(u0 + 0.2, u1 - 0.2, v - 0.2, v + 0.2, z - 0.03, z, WHITE); u = u0 + 0.25
                m, hi = R.choice(GOODS), R.uniform(0.12, 0.38)
                while u < u1 - 0.35:
                    if R.random() < 0.22: m, hi = R.choice(GOODS), R.uniform(0.1, 0.4)
                    a = R.uniform(0.05, 0.13); inn.box(u, u + a, v - 0.15 + R.uniform(0, 0.08), v + 0.15, z, z + hi * R.uniform(0.85, 1.05), m); u += a + R.uniform(0.004, 0.03)
    b.box(0, width, -D, 0, G, top, high); b.box(-0.02, width + 0.02, -D, 0.14, top, top + 0.22, trim); b.box(0, width, -0.25, 0, top + 0.2, top + R.uniform(0.6, 1.0), high)
    n = max(2, round(width / style.get("pitch", 3.0))); s = width / n; bal, odd = Batch(o, along, out), R.randrange(2)
    for f in range(floors):
        z = G + f * FL
        for i in range(n):
            u = (i + 0.5) * s; hw = style.get("half", 0.7); a, c = z + style.get("sill", 0.9), z + FL - 0.45; open_ = style.get("balcony", 0) and (i + odd) % style["balcony"] == 0
            if open_: a, hw = z + 0.08, 1.0
            b.box(u - hw - 0.1, u + hw + 0.1, 0, 0.05, c, c + 0.12, trim); b.box(u - hw - 0.14, u + hw + 0.14, 0, 0.1, a - 0.08, a, trim)
            w.box(u - hw, u + hw, 0.0, 0.012, a, c, DARK if R.random() < 0.7 else R.choice(CURTAIN))
            for q in np.linspace(-hw, hw, style.get("panes", 2) + 1): w.box(u + q - 0.03, u + q + 0.03, 0.0, 0.05, a, c, style["frame"])
            for q in (a, c - 0.05) + ((a + (c - a) * 0.68,) if style.get("strips") else ()): w.box(u - hw, u + hw, 0.0, 0.05, q, q + 0.05, style["frame"])
            if style.get("strips"): b.box(u - hw, u + hw, 0.0, 0.03, z - 0.33, a - 0.08, style["panel"])
            if open_:
                bal.box(u - 1.4, u + 1.4, 0, 1.15, z - 0.12, z + 0.03, trim)
                if style.get("solid"): bal.box(u - 1.4, u + 1.4, 1.05, 1.15, z, z + 0.95, high); [bal.box(u + e - 0.05, u + e + 0.05, 0, 1.1, z, z + 0.95, high) for e in (-1.35, 1.35)]
                else:
                    bal.box(u - 1.4, u + 1.4, 1.08, 1.13, z + 1.0, z + 1.05, style["frame"])
                    for q in np.arange(-1.38, 1.39, 0.125): bal.box(u + q - 0.01, u + q + 0.01, 1.09, 1.12, z, z + 1.0, style["frame"])
            elif R.random() < style.get("ac", 0): x.box(u - 0.42, u + 0.42, 0.02, 0.36, a - 0.75, a - 0.18, WHITE); x.rod(u - 0.1, 0.375, a - 0.6, a - 0.3, 0.02, 0.02, BLACK)
    for u in (0.25, width - 0.25): x.rod(u, 0.07, 0.2, top, 0.05, 0.05, trim)                              # rain pipes
    for u, d in ((0, -1), (width, 1)):
        for f in range(floors):
            for v in (-3, -7, -11): w.box(*sorted((u, u + d * 0.03)), v - 0.6, v + 0.6, G + f * FL + 0.95, G + f * FL + 2.4, DARK); b.box(*sorted((u, u + d * 0.08)), v - 0.7, v + 0.7, G + f * FL + 0.85, G + f * FL + 0.95, trim)
    if style.get("canopy"): c = style["canopy"]; x.box(0, width, 0, c, G - 0.75, G - 0.5, style["canopy_mat"]); x.box(0, width, c - 0.05, c, G - 0.85, G - 0.3, style["canopy_mat"])
    b.done("walls", number(2)); w.done("windows", number(8)); inn.done("inside", number(10)); bal.done("balconies", number(9)); x.done("fittings", number(9))
    u = 0.0; names = [name] if name else []
    while u < width - 3:                                                                                  # one board per shop
        l = min(width - u, R.uniform(4.5, 8)); board = R.choice(SIGNBACK); nm = names.pop() if names else R.choice(NAMES); no = number(5); z0, z1 = G - 0.98, G - 0.22; v = style.get("canopy", 0) + 0.03
        g = Batch(o, along, out); g.box(u + 0.15, u + l - 0.15, v, v + 0.12, z0, z1, board); g.done("board", no); light = SIGNBACK.index(board) != 5
        text(nm, Vector(g.p(u + l / 2, v + 0.13, (z0 + z1) / 2)), min(0.52, (l - 0.7) / (0.66 * len(nm))), along, out, LETTER[light], no); u += l
        if R.random() < style.get("flags", 0): g = Batch(o, along, out); z = R.uniform(4.6, 6); g.box(u - 0.1, u - 0.02, 0.1, 1.0, z, z + 1.1, R.choice(SIGNBACK)); g.done("flag sign", number(5))


# ------------------------------------------------------------ cars, trees, things on the pavement
CARS, MOVING, LAST = {}, [], []
BODY = {"119c5e": "mat_body", "480c07": "paint", "4a169a": "Material.023", "9482f2": "Material.004", "95f32d": "Material.072", "b72119": "Main_Body", "c2fd07": "CarPaint"}     # plain paint: any colour
SHIFT = {"6c2f64": ("CarExtirior", [(0.5, 1), (0.5, 0.0), (0.12, 0.75)]), "72f366": ("paint_low", [(0.5, 0.0), (0.5, 0.35), (0.98, 0.8)]), "d4ac03": ("material.001", [(0.5, 1), (0.5, 0.3)]), "bec38f": ("Body", [(0.5, 0.25), (0.5, 0.0)])}     # painted in a picture: turn its hue, take out colour
def car(x, y, way, z, moves=0.0):
    """One of eleven modelled cars (sim/cars.py), its wheels on the road at height z. moves: metres per second, only in the video."""
    if not CARS:
        with bpy.data.libraries.load(f"{AS}/cars/cars.blend") as (a, b): b.objects = list(a.objects)
        CARS.update({o.name[4:10]: o for o in b.objects})
    k = R.choice([q for q in ["119c5e", "119c5e", "480c07", "480c07", "4a169a", "6c2f64", "6c2f64", "bec38f", "72f366", "9482f2", "95f32d", "b72119", "c2fd07", "d4ac03", "d4ac03"] if q not in LAST[-4:]]); LAST.append(k); src = CARS[k]
    o = bpy.data.objects.new("car", src.data); o.location, o.rotation_euler, o.pass_index = (x, y + R.uniform(-0.08, 0.08), z), (0, 0, (0 if way > 0 else math.pi) + R.uniform(-0.02, 0.02)), number(6); scene.collection.objects.link(o)
    want, c = (BODY.get(k), R.choice(range(len(PAINT)))) if k in BODY else (SHIFT[k][0], R.choice(SHIFT[k][1]))
    for i, sl in enumerate(o.material_slots):
        if not sl.material or sl.material.name.split(".blend")[0] != want: continue
        nm = f"{k}-{c}"; m = bpy.data.materials.get(nm)
        if not m:
            m = sl.material.copy(); m.name = nm; n, l = m.node_tree.nodes, m.node_tree.links; q = next(t for t in n if t.type == "BSDF_PRINCIPLED").inputs["Base Color"]
            if k in BODY: [l.remove(t) for t in list(q.links)]; q.default_value = (*COLOUR[c], 1)
            elif q.links: h = n.new("ShaderNodeHueSaturation"); h.inputs["Hue"].default_value, h.inputs["Saturation"].default_value = c; t = q.links[0].from_socket; l.new(t, h.inputs["Color"]); l.new(h.outputs[0], q)
        sl.link = "OBJECT"; sl.material = m
    if moves: MOVING.append((o, x, way * moves))
    return o


def load(name, want):
    with bpy.data.libraries.load(f"{AS}/{name}/{name}.blend") as (a, b): b.objects = [n for n in a.objects if n in want]
    return {o.name.split(".")[0]: o for o in b.objects}


def put(src, x, y, z=0.0, turn=0.0, size=1.0, no=0):
    o = bpy.data.objects.new(src.name, src.data); o.location, o.rotation_euler, o.scale, o.pass_index = (x, y, z), (0, 0, turn), size if isinstance(size, tuple) else (size,) * 3, no; scene.collection.objects.link(o); return o


PROPS = {}
def prop(name, x, y, z=0.0, turn=None, size=1.0, parts=None, no=None):
    """A scanned thing, standing on z."""
    if name not in PROPS:
        with bpy.data.libraries.load(f"{AS}/{name}/{name}.blend") as (a, b): b.objects = [n for n in a.objects if parts is None or n in parts]
        q = [o for o in b.objects if o and o.type == "MESH"]; PROPS[name] = (q, min(min(v.co.z for v in o.data.vertices) for o in q))
    q, low = PROPS[name]; no = no or number(7); t = R.uniform(0, 6.28) if turn is None else turn
    for o in q: put(o, x, y, z - low * size, t, size, no)


def heap(x, y, along=1.6, z=0.0):
    """What gathers in front of a shop: boxes, crates, bags, a plant, a board."""
    kind = R.random()
    if kind < 0.45:
        for _ in range(R.randrange(3, 7)):
            u, v, s = x + R.uniform(-along / 2, along / 2), y + R.uniform(-0.18, 0.18), R.uniform(0.9, 1.35); t = R.uniform(-0.3, 0.3); prop("cardboard_box_01", u, v, z, t, s)
            if R.random() < 0.6: prop("cardboard_box_01", u + R.uniform(-0.05, 0.05), v, z + 0.34 * s, t + R.uniform(-0.3, 0.3), s * 0.95)
    elif kind < 0.65: [prop("plastic_crate_01", x + 0.45 * i, y, z + 0.26 * j, 1.57 + R.uniform(-0.05, 0.05)) for i in range(3) for j in range(R.randrange(1, 5))]
    elif kind < 0.8: [prop("trashbag", x + R.uniform(-0.6, 0.6), y + R.uniform(-0.15, 0.15), z, None, R.uniform(0.9, 1.3)) for _ in range(3)]
    elif kind < 0.92: prop("potted_plant_01", x, y, z, None, R.uniform(1.0, 1.4))
    else: prop("standing_chalkboard_01", x, y, z, R.uniform(-0.3, 0.3))


def cover(x, y, z): prop("water_manhole_cover", x, y, z - 0.035, None, 1.0, no=1001)


TREES = {}
def tree(x, y, high, autumn=False):
    """Scanned tree. Bark below 3.2 m counts as trunk, the rest as crown (sorted out in shot())."""
    name, full = "jacaranda_tree", 19.5
    if name not in TREES:
        TREES[name] = load(name, [name + "_LOD1"])[name + "_LOD1"]
        for m in TREES[name].data.materials:
            if "leaves" not in m.name: m.pass_index = 3
            else:
                m.pass_index = 4; n, l = m.node_tree.nodes, m.node_tree.links
                if not autumn:                                                                            # lighter, sunlit green
                    b = next(q for q in n if q.type in ("BSDF_PRINCIPLED", "GROUP")); i = next(q for q in b.inputs if q.type == "RGBA" and q.links); h = n.new("ShaderNodeHueSaturation"); h.inputs["Hue"].default_value, h.inputs["Saturation"].default_value, h.inputs["Value"].default_value = 0.485, 1.05, 2.1; src = i.links[0].from_socket; l.new(src, h.inputs["Color"]); l.new(h.outputs[0], i)
                if autumn:
                    n, l = m.node_tree.nodes, m.node_tree.links; b = next(q for q in n if q.type in ("BSDF_PRINCIPLED", "GROUP")); i = next(q for q in b.inputs if q.type == "RGBA" and q.links); s = i.links
                    if s: h = n.new("ShaderNodeHueSaturation"); h.inputs["Hue"].default_value, h.inputs["Saturation"].default_value, h.inputs["Value"].default_value = R.uniform(0.4, 0.44), 1.3, 2.2; src = s[0].from_socket; l.new(src, h.inputs["Color"]); l.new(h.outputs[0], i)
    count[3] += 1; put(TREES[name], x, y, 0.02, R.uniform(0, 6.28), (high / full * 0.6 * R.uniform(0.9, 1.15), high / full * 0.6 * R.uniform(0.9, 1.15), high / full), 3500 + count[3]); g = Batch(); g.box(x - 0.65, x + 0.65, y - 0.55, y + 0.55, -0.1, 0.006, SOIL); g.done("soil", 1001)


LEAF = leaf("palm leaf", (0.09, 0.17, 0.04)); BARK = None
def crown(seed):
    r = random.Random(seed); b = Batch()
    for k in range(26):
        az, a = k * 2.39996 + r.uniform(-0.2, 0.2), math.radians(78 - 110 * (k / 25) + r.uniform(-6, 6)); L = r.uniform(2.2, 2.9); c, s, pts, p = math.cos(az), math.sin(az), [], Vector((0, 0, 0))
        for i in range(25): pts.append(p.copy()); p = p + Vector((math.cos(a) * c, math.cos(a) * s, math.sin(a))) * (L / 24); a -= math.radians(2.6 + 0.2 * i)
        side = Vector((-s, c, 0))
        for i in range(24):
            q, d = pts[i], pts[i + 1] - pts[i]; b.poly([tuple(q - side * 0.018), tuple(q + side * 0.018), tuple(pts[i + 1])], [(0, 1, 2)], LEAF)
            for half in (0.0, 0.33, 0.66):
                q2, ln, e = q + d * half, 0.7 * math.sin(math.pi * min(1, 0.14 + 0.84 * (i + half) / 24)), d.normalized() * 0.022
                for sg in (-1, 1):
                    mid = q2 + side * sg * ln * 0.5 + d.normalized() * ln * 0.25 - Vector((0, 0, ln * 0.06)); tip = q2 + side * sg * ln * 0.85 + d.normalized() * ln * 0.45 - Vector((0, 0, ln * r.uniform(0.3, 0.55)))
                    b.poly([tuple(q2 - e), tuple(q2 + e), tuple(mid + e), tuple(mid - e), tuple(tip)], [(0, 1, 2, 3), (3, 2, 4)], LEAF)
    o = b.done(f"crown{seed}", 0); me = o.data; bpy.data.objects.remove(o); return me


CROWNS = []
def palm(x, y):
    global BARK
    if not CROWNS: CROWNS.extend(crown(s) for s in range(5)); BARK = scan("palm_tree_bark", 0.9, bump=0.8)
    h, lean, az, no = R.uniform(6, 9), math.radians(R.uniform(0, 2.5)), R.uniform(0, 6.28), number(3) - 3000; b, N, K, pts = Batch(), 18, 40, []; off = lambda z: math.tan(lean) * z
    for i in range(K + 1):
        z = h * i / K; rad = 0.15 + 0.1 * math.exp(-z / 0.45) - 0.03 * z / h + 0.006 * math.sin(z * 38)
        pts += [(x + math.cos(az) * off(z) + rad * math.cos(6.28318 * j / N), y + math.sin(az) * off(z) + rad * math.sin(6.28318 * j / N), z) for j in range(N)]
    b.poly(pts, [(i * N + j, i * N + (j + 1) % N, (i + 1) * N + (j + 1) % N, (i + 1) * N + j) for i in range(K) for j in range(N)], BARK); b.done("trunk", 3000 + no, True)
    o = bpy.data.objects.new("crown", R.choice(CROWNS)); o.location, o.rotation_euler, o.scale, o.pass_index = (x + math.cos(az) * off(h), y + math.sin(az) * off(h), h - 0.05), (0, 0, R.uniform(0, 6.28)), [R.uniform(0.9, 1.15)] * 3, 4000 + no; scene.collection.objects.link(o)


def pole(x, y, h=7.0, m=None, arm=0, sign=None):
    b = Batch(); m = m or STEEL; b.rod(x, y, 0, 0.9, 0.09, 0.085, m); b.rod(x, y, 0.9, h, 0.06, 0.045, m)
    if arm: b.box(x - 0.03, x + 0.03, *sorted((y, y + arm)), h - 0.1, h - 0.04, m); b.box(x - 0.11, x + 0.11, *sorted((y + arm * 0.72, y + arm)), h - 0.16, h - 0.08, WHITE)
    b.done("pole", number(3), True)
    if sign: g = Batch(); g.box(x - 0.02, x + 0.03, y - 0.32, y + 0.32, 2.4, 3.0, sign); g.done("plate", number(5))


def bin_(x, y): b = Batch(); b.rod(x, y, 0, 0.06, 0.2, 0.2, BLACK, 28); b.rod(x, y, 0.06, 0.98, 0.25, 0.27, plain("bin", (0.03, 0.055, 0.04), 0.5), 28); b.rod(x, y, 0.98, 1.05, 0.29, 0.28, STEEL, 28); b.rod(x, y, 1.05, 1.2, 0.27, 0.1, BLACK, 28); b.done("bin", number(7), bevel=0.008)


def cafe(x, y, sets):
    no = number(7); put(sets["outdoor_table_chair_set_01_table"], x, y, 0.12, 0, 1, no); put(sets["outdoor_table_chair_set_01_chair_01"], x + 0.75, y, 0.12, 1.57 + R.uniform(-0.3, 0.3), 1, no); put(sets["outdoor_table_chair_set_01_chair_02"], x - 0.75, y, 0.12, -1.57 + R.uniform(-0.3, 0.3), 1, no)


def row(y, out, start, stop, make, gaps=()):
    """Buildings side by side along the street, front at y."""
    x = start
    while x < stop:
        w = R.uniform(11, 20); g = next((g for g in gaps if x < g[1] and x + w > g[0]), None)
        if g and x < g[0] - 7: w = g[0] - x
        elif g: x = g[1]; continue
        make((x, y + R.uniform(-0.12, 0.12) * out), (1, 0), (0, out), w); x += w


# ------------------------------------------------------------ the scenes
def sky(name, turn, strength): 
    w = bpy.data.worlds.new("sky"); scene.world = w; w.use_nodes = True; n, l = w.node_tree.nodes, w.node_tree.links; t = n.new("ShaderNodeTexEnvironment"); t.image = bpy.data.images.load(f"{AS}/{name}.exr"); mp = n.new("ShaderNodeMapping")
    mp.inputs["Rotation"].default_value = (0, 0, math.radians(turn)); l.new(n.new("ShaderNodeTexCoord").outputs["Generated"], mp.inputs[0]); l.new(mp.outputs[0], t.inputs[0]); l.new(t.outputs[0], n["Background"].inputs[0]); n["Background"].inputs[1].default_value = strength


FAR = 160.0
def ground(strips, base):
    g = Batch(); g.box(-3 * FAR, 3 * FAR, -3 * FAR, 3 * FAR, -0.6, -0.4, base)
    for y0, y1, z, m in strips: g.box(-FAR, FAR, y0, y1, -0.4, z, m)
    return g


def deira():
    """Pavement 3.7 m wide with shops right beside it, a kerb, two lanes, parked cars on the far side."""
    road, slab, slab2, kerb = scan("asphalt_02", 3.0, (1.5, 1.48, 1.42)), scan("brick_pavement_02", 1.8, (1.25, 1.15, 1.0)), scan("concrete_pavement", 2.5), scan("concrete_wall_008", 2.0)
    g = ground([(-1.5, 3, 0.0, slab), (-1.72, -1.5, 0.01, kerb), (-9.3, -1.72, -0.13, road), (-9.5, -9.3, 0.01, kerb), (-13, -9.5, 0.0, slab2)], road); g.box(26, 33, 3, 90, -0.4, -0.1, road); g.box(26, 33, -90, -13, -0.4, -0.1, road)
    for x in np.arange(-FAR, FAR, 5): g.box(x, x + 2.2, -5.0, -4.9, -0.13, -0.126, LINE)
    g.done("ground", 1001); cover(6.8, -0.6, 0.0); [cover(x, y, -0.13) for x, y in ((-7, -6.5), (12, -3.2), (31, -6.4))]
    walls = [scan(t, 3.0, c, wall=True) for t, c in (("yellow_plaster", (1.45, 1.4, 1.25)), ("beige_wall_001", (1.6, 1.52, 1.36)), ("painted_plaster_wall", (1.4, 1.3, 1.15)), ("white_stucco", (1.15, 1.12, 1.04)), ("grey_plaster_02", (1.35, 1.3, 1.2)))]; trim = scan("concrete_wall_008", 3.0, (1.3, 1.25, 1.15)); tin = scan("painted_metal_shutter", 2.0, (0.8, 0.8, 0.8))
    def make(o, a, n, w, near=False):
        st = dict(trim=trim, frame=R.choice([BLACK, FRAME, STEEL]), balcony=R.choice([0, 2, 3]), solid=R.random() < 0.6, ac=0.45, flags=0.5, half=R.choice([0.6, 0.8]), pitch=R.uniform(2.8, 3.6), floor=3.1)
        if near: st.update(canopy=1.2, canopy_mat=tin)
        building(o, a, n, w, R.randrange(3, 8), R.choice(walls), R.choice(walls), st, "SOLANO HARDWARE" if near and -4 < o[0] < 8 else None)
    row(2.3, -1, -120, 130, lambda *q: make(*q, near=True), [(26, 33)]); row(-13, 1, -120, 130, make, [(26, 33)])
    for y0, d in ((17, 1), (-44, -1)):
        for j in range(3): building((26, y0 + d * j * 17), (0, 1), (1, 0), 16, R.randrange(3, 7), walls[1], R.choice(walls), dict(trim=trim, frame=FRAME, ac=0.4)); building((33, y0 + d * j * 17), (0, 1), (-1, 0), 16, R.randrange(3, 7), walls[2], R.choice(walls), dict(trim=trim, frame=FRAME, ac=0.4))
    for x in np.arange(-100, 110, 5.3):
        if not 22 < x < 37 and R.random() < 0.85: car(x + R.uniform(-0.3, 0.3), -8.2, 1, -0.13)
    for x in (-31, -12, 13, 52): car(x, -3.3, -1, -0.13, 4.0)
    for x in (-3.4, 2.6, 7.7, 11.9, 17.6, 40, 48): heap(x, 1.72)
    for x in (-15, 4.6, 18.4, 39, 61): prop(R.choice(["utility_box_01", "utility_box_02"]), x, -12.4, 0.0, 0.0)
    for x in (-6, 9, 15.2, 44): heap(x, -12.3)
    for x in np.arange(-94, 110, 9.4):
        if not 23 < x < 36: palm(x + R.uniform(-0.6, 0.6), -10.3)
    for x in np.arange(-90, 110, 17): pole(x + 4, -1.15, 6.5, STEEL, -1.8, R.choice(SIGNBACK))
    for x in (9.5, 21, -8): bin_(x, -1.1)
    sky("kloofendal_48d_partly_cloudy_puresky", 171, 1.0); return 2.25, 2600, (0.6, 0.62, 0.62)


def bristol():
    """A wide paved street without cars. Stone blocks, window strips with green panels, a long canopy on the right, white poles, autumn trees."""
    slab, light, road = scan("concrete_pavement_02", 2.4, (0.95, 1.0, 1.08)), scan("concrete_pavement", 2.6, (1.08, 1.08, 1.08)), scan("asphalt_02", 3.0)
    g = ground([(-7, 6.5, 0.0, slab), (-12, -7, 0.004, light), (6.5, 11, 0.004, light)], road)
    for x in np.arange(-96, 100, 12): g.box(x, x + 0.45, -7, 6.5, 0, 0.003, light)
    g.done("ground", 1001); [cover(x, y, 0.0) for x, y in ((4.8, 1.6), (15, -2.2), (-6, -3))]
    stone = [scan("large_sandstone_blocks_01", 3.2, (1.25, 1.15, 1.0), wall=True), scan("white_sandstone_blocks_02", 3.0, (1.15, 1.05, 0.9), wall=True), scan("beige_wall_001", 3.0, (1.25, 1.12, 0.92), wall=True), scan("factory_brick", 2.5)]; trim = scan("concrete_wall_008", 3.0, (1.35, 1.3, 1.2)); green = plain("green panel", (0.18, 0.27, 0.23), 0.4)
    def make(o, a, n, w, canopy=0.0):
        st = dict(trim=trim, frame=R.choice([WHITE, FRAME]), strips=R.random() < 0.7, panel=green, half=1.05, panes=3, pitch=3.4, floor=3.5, ground=4.6, sill=1.0, bay=6.5)
        if canopy: st.update(canopy=canopy, canopy_mat=BLACK)
        building(o, a, n, w, R.randrange(3, 6), stone[1], R.choice(stone), st, "MARLOW & FINCH" if canopy and -6 < o[0] < 10 else None)
    row(-12, 1, -120, 130, lambda *q: make(*q, canopy=2.6), [(-26, -14)]); row(11, -1, -120, 130, make, [(24, 34)])
    for j in range(3): building((-26, -43 - 17 * j), (0, 1), (1, 0), 16, 4, stone[0], stone[0], dict(trim=trim, frame=WHITE)); building((-14, -43 - 17 * j), (0, 1), (-1, 0), 16, 4, stone[2], stone[2], dict(trim=trim, frame=WHITE)); building((24, 26 + 17 * j), (0, 1), (1, 0), 16, 4, stone[2], stone[3], dict(trim=trim, frame=WHITE)); building((34, 26 + 17 * j), (0, 1), (-1, 0), 16, 4, stone[1], stone[1], dict(trim=trim, frame=WHITE))
    for x, y in ((-34, 4.5), (-20, 4.5), (13, 4.6), (27, 4.4), (41, 4.6), (19, -5.2), (48, -5.2), (62, 4.5), (70, -5.2), (-48, -5)): tree(x, y, R.uniform(9, 12), True)
    for x in np.arange(-88, 100, 11): pole(x + 3, -6.2, 7.5, WHITE)
    for x in np.arange(-80, 100, 22): pole(x + 7, 5.6, 6.0, BLACK, -1.2, R.choice(SIGNBACK))
    seats = load("modular_street_seating", ["seat", "legs_single", "legs_double", "seat_back"]); box = load("planter_box_01", ["planter_box_01"])["planter_box_01"]
    for x, y in ((10, -4), (-9, 3.2), (24, 1.5)):
        no = number(7); b = Batch(); [b.box(x - 1.1, x + 1.1, y - 0.25 + i * 0.17, y - 0.11 + i * 0.17, 0.42, 0.47, plain("timber", (0.25, 0.14, 0.07))) for i in range(3)]; [b.box(x + e - 0.04, x + e + 0.04, y - 0.22, y + 0.22, 0, 0.42, BLACK) for e in (-0.9, 0.9)]; b.done("bench", no); put(box, x + 1.9, y, 0, 0.0, 1.3, number(7))
    for x, y in ((6.5, 5.3), (17, -6.6), (-13, 5.2)): bin_(x, y)
    sky("kloofendal_overcast_puresky", 40, 1.0); return 1.55, 5000, (0.6, 0.64, 0.7)


def shanghai():
    """Pavement under plane trees: brick and stone fronts right beside it, trees at the kerb on both sides, dappled light."""
    road, slab, kerb = scan("worn_asphalt", 3.0, (1.3, 1.3, 1.3)), scan("concrete_pavement", 2.2, (0.95, 0.95, 0.98)), scan("concrete_wall_008", 2.0)
    g = ground([(-3.2, 2.4, 0.0, slab), (2.4, 2.6, 0.01, kerb), (2.6, 12.0, -0.13, road), (12.0, 12.2, 0.01, kerb), (12.2, 16.5, 0.0, slab)], road); g.box(-FAR, FAR, 2.72, 2.84, -0.13, -0.126, worn("yellow line", (0.6, 0.42, 0.05)))
    for x in np.arange(-FAR, FAR, 6): g.box(x, x + 2.5, 7.25, 7.35, -0.13, -0.126, LINE)
    g.done("ground", 1001)
    walls = [scan("brick_wall_001", 2.6, (1.1, 0.95, 0.9), wall=True), scan("red_brick_03", 2.4, wall=True), scan("grey_plaster_02", 3.0, (1.2, 1.17, 1.1), wall=True), scan("beige_wall_001", 3.0, (1.15, 1.08, 0.95), wall=True), scan("white_sandstone_blocks_02", 3.0, wall=True)]; trim = scan("concrete_wall_008", 3.0, (1.1, 1.08, 1.0))
    def make(o, a, n, w): building(o, a, n, w, R.randrange(2, 6), R.choice(walls), R.choice(walls), dict(trim=trim, frame=R.choice([BLACK, BLACK, FRAME]), balcony=R.choice([0, 0, 3]), ac=0.25, flags=0.25, half=R.choice([0.55, 0.8]), pitch=R.uniform(2.6, 3.3), floor=3.2, panes=2), "NORTH QUAY TEA" if n[1] > 0 and -4 < o[0] < 9 else None)
    row(-3.2, 1, -120, 130, make, [(36, 42)]); row(16.5, -1, -120, 130, make, [(-20, -12)])
    for x in np.arange(-90, 100, 9.5): tree(x + R.uniform(-0.6, 0.6), 1.75, R.uniform(13, 16)); tree(x + 4 + R.uniform(-0.6, 0.6), 12.95, R.uniform(13, 16))
    for x in np.arange(-90, 100, 6.1):
        if R.random() < 0.55: car(x, 10.9, -1, -0.13)
    for x in (-17, 22, 49): car(x, 4.9, 1, -0.13, 5.0)
    for x in (-3.4, 9.6, 17.2, 33): heap(x, -2.75)
    for x in (4.4, 26): prop("utility_box_02", x, 2.0, 0.0, 3.14)
    [cover(x, y, z) for x, y, z in ((3.1, 0.9, 0.0), (9, 6.2, -0.13), (-8, 9, -0.13))]
    for x in np.arange(-85, 100, 20): pole(x + 6, 2.1, 6.5, BLACK, 2.0, SIGNBACK[0])
    sets = load("outdoor_table_chair_set_01", ["outdoor_table_chair_set_01_table", "outdoor_table_chair_set_01_chair_01", "outdoor_table_chair_set_01_chair_02"]); box = load("planter_box_01", ["planter_box_01"])["planter_box_01"]
    for x in (-6, 5.2, 14, 27): cafe(x, -2.3, sets)
    for x in (8.3, 19, -11): bin_(x, 1.6); put(box, x + 2.4, -2.7, 0.0, 0, 1.4, number(7))
    sky("kloofendal_43d_clear_puresky", -61, 1.0); return 2.75, 900, (0.5, 0.56, 0.5)


exposure, HAZE, AIR = globals()[NAME]()                                                                   # exposure in stops; haze: metres until 63% is air, and its colour

# ------------------------------------------------------------ camera and rendering, on the processor: the graphics card belongs to the sprint
cam = bpy.data.cameras.new("cam"); co = bpy.data.objects.new("cam", cam); scene.collection.objects.link(co); scene.camera = co
def pano(tall):
    cam.type = "PANO"
    for holder in (cam, getattr(cam, "cycles", None)):
        if holder is not None and hasattr(holder, "panorama_type"):
            holder.panorama_type = "EQUIRECTANGULAR"; holder.latitude_min, holder.latitude_max, holder.longitude_min, holder.longitude_max = -math.radians(tall / 2), math.radians(tall / 2), -math.pi, math.pi; return
    raise SystemExit("no panorama camera in this Blender")
co.rotation_euler = (math.radians(90), 0, math.radians(-90)); cam.clip_end, cam.clip_start = 5000, 0.02
scene.render.engine = "CYCLES"; cy = scene.cycles; cy.device, cy.use_denoising, cy.max_bounces, cy.diffuse_bounces, cy.transparent_max_bounces, cy.use_adaptive_sampling, cy.sample_clamp_indirect = "CPU", True, 6, 3, 12, True, 8.0
cy.adaptive_threshold = 0.03; scene.render.threads_mode, scene.render.threads = "FIXED", 28
scene.view_settings.view_transform, scene.view_settings.exposure = "AgX", exposure
scene.view_settings.look = "AgX - Medium High Contrast"; vl = bpy.context.view_layer; vl.use_pass_z = True
def air():
    """More air, less colour with distance: 1 - exp(-distance / HAZE), not on the sky itself."""
    t = bpy.data.node_groups.new("air", "CompositorNodeTree"); scene.compositing_node_group = t; n, l = t.nodes, t.links; t.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor"); a, o = n.new("CompositorNodeRLayers"), n.new("NodeGroupOutput")
    e = n.new("ShaderNodeMath"); e.operation = "MULTIPLY"; e.inputs[1].default_value = -1 / HAZE; l.new(a.outputs["Depth"], e.inputs[0]); x = n.new("ShaderNodeMath"); x.operation = "EXPONENT"; l.new(e.outputs[0], x.inputs[0]); d = n.new("ShaderNodeMath"); d.operation = "SUBTRACT"; d.inputs[0].default_value = 1; l.new(x.outputs[0], d.inputs[1])
    k = n.new("ShaderNodeMath"); k.operation = "MULTIPLY"; l.new(d.outputs[0], k.inputs[0]); sky_ = n.new("ShaderNodeMath"); sky_.operation = "LESS_THAN"; sky_.inputs[1].default_value = 4000; l.new(a.outputs["Depth"], sky_.inputs[0]); l.new(sky_.outputs[0], k.inputs[1])
    m = n.new("ShaderNodeMix"); m.data_type = "RGBA"; l.new(k.outputs[0], m.inputs[0]); l.new(a.outputs["Image"], m.inputs[6]); m.inputs[7].default_value = (*AIR, 1); l.new(m.outputs[2], o.inputs[0])
air(); r = scene.render; r.resolution_percentage, r.use_persistent_data = 100, True


def shot(x, width, samples, tall, path, layers):
    pano(tall); co.location = (x, 0, 1.65); r.resolution_x, r.resolution_y = width, round(width * tall / 360); cy.samples = samples; s = r.image_settings
    vl.use_pass_object_index = vl.use_pass_material_index = layers
    def kind(k):
        if hasattr(s, "media_type"): s.media_type = k
    if not layers: kind("IMAGE"); s.file_format, s.quality, s.color_mode = "JPEG", 93, "RGB"; r.filepath = path + ".jpg"; bpy.ops.render.render(write_still=True); return
    kind("MULTI_LAYER_IMAGE"); s.file_format, s.color_depth = "OPEN_EXR_MULTILAYER", "32"; r.filepath = path + ".exr"; bpy.ops.render.render(write_still=True)
    import OpenImageIO as oiio
    f, found = oiio.ImageInput.open(path + ".exr"), {}
    while True:
        for i, c in enumerate(f.spec().channelnames): found[c] = (f.current_subimage(), i)
        if not f.seek_subimage(f.current_subimage() + 1, 0): break
    def ch(end): sub, i = next(v for k, v in found.items() if k.endswith(end)); return np.asarray(f.read_image(sub, 0, i, i + 1, "float")).reshape(r.resolution_y, r.resolution_x)
    z, ob, ma = ch("Depth.Z"), np.round(ch("Object Index.X")).astype(int), np.round(ch("Material Index.X")).astype(int); f.close(); os.remove(path + ".exr"); h = r.resolution_y
    up = z * np.sin((h / 2 - np.arange(h) - 0.5) / h * math.radians(tall))[:, None] + 1.65; ident = np.where(ma > 0, ma * 1000 + ob % 1000, ob); wood = (ma == 3) & (up > 3.2); ident = np.where(wood, 4000 + ob % 1000, ident)
    np.savez_compressed(path + ".npz", dist=np.where(z > 4000, np.inf, z).astype(np.float32), ident=ident.astype(np.int32), pos=np.array([x, 0, 1.65]), tall=tall, heading=0.0)
    kind("IMAGE"); s.file_format, s.color_mode, s.color_depth = "PNG", "RGB", "8"; bpy.data.images["Render Result"].save_render(path + ".png")


if MODE == "spots":
    W, N = int(argv[3]) if len(argv) > 3 else 2880, int(argv[4]) if len(argv) > 4 else 24
    for x in argv[2].split(","): shot(float(x), W, N, 120.0, f"{OUT}/spot_{float(x):05.1f}", True); print("SPOT", x, flush=True)
elif MODE == "photo":
    W = int(argv[5]) if len(argv) > 5 else 960; cam.type, cam.angle = "PERSP", math.radians(72); co.location = (float(argv[4]) if len(argv) > 4 else 0, 0, 1.65); r.resolution_x, r.resolution_y, cy.samples = W, W * 9 // 16, 48; s = r.image_settings; s.file_format = "JPEG"; s.quality = 93
    for yaw in argv[2].split(","): co.rotation_euler = (math.radians(91), 0, math.radians(float(yaw) - 90)); r.filepath = os.path.abspath(argv[3].replace("%d", yaw)); bpy.ops.render.render(write_still=True)
elif MODE == "video":
    metres, fps, W, few = float(argv[2]), int(argv[3]), int(argv[4]), int(argv[5]) if len(argv) > 5 else 6; cy.adaptive_threshold, cy.denoising_quality = 0.1, "BALANCED"; N = int(metres / 1.4 * fps) + 1; os.makedirs(f"{OUT}/walk", exist_ok=True)
    for i in range(N):
        p = f"{OUT}/walk/{i:04d}"
        for o, x0, v in MOVING: o.location.x = x0 + v * i / fps
        if not os.path.exists(p + ".jpg"): shot(i * 1.4 / fps, W, few, 180.0, p, False)
        print("FRAME", i + 1, "of", N, flush=True)
