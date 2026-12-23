"""Turns the downloaded car models into one library: true length, front along +x, wheels on z = 0. blender -b --factory-startup -P sim/cars.py
The models are free ones from Sketchfab (via Objaverse) whose makers say they built them; none comes out of a game. Makers and licences: out/assets/cars/credits.json. Only the simulated scenes use them."""
import json, math, os
import bpy
from mathutils import Matrix, Vector
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out/assets/cars")
#        front, length in metres, parts to leave out
CARS = {"119c5e": ("+y", 4.87, ()), "480c07": ("-y", 4.70, ()), "4a169a": ("-x", 4.46, ()), "6c2f64": ("-y", 4.18, ()), "72f366": ("-y", 4.35, ()), "9482f2": ("+y", 4.36, ()),
        "95f32d": ("-x", 4.70, ()), "b72119": ("-y", 4.49, ()), "bec38f": ("-y", 4.55, ()), "c2fd07": ("-y", 3.57, ()), "d4ac03": ("-y", 3.99, ("Plane_road",))}
bpy.ops.wm.read_factory_settings(use_empty=True); keep = set()
for k, (front, length, drop) in CARS.items():
    old = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=f"{D}/{k}.glb"); bpy.context.view_layer.update(); new = [o for o in bpy.data.objects if o not in old]; ms = []
    for o in new:
        if o.type != "MESH" or any(o.name.startswith(d) for d in drop) or not len(o.data.polygons): continue
        me, mw = o.data.copy(), o.matrix_world.copy(); me.transform(mw)
        if mw.determinant() < 0: me.flip_normals()
        q = bpy.data.objects.new("part", me); bpy.context.scene.collection.objects.link(q); ms.append(q)
    for o in new: bpy.data.objects.remove(o)
    turn = Matrix.Rotation({"+x": 0, "+y": -math.pi / 2, "-x": math.pi, "-y": math.pi / 2}[front], 4, "Z")
    bpy.ops.object.select_all(action="DESELECT"); [q.select_set(True) for q in ms]; bpy.context.view_layer.objects.active = ms[0]; bpy.ops.object.join(); o = bpy.context.view_layer.objects.active; o.data.transform(turn)
    xs = sorted(v.co.x for v in o.data.vertices); ys = sorted(v.co.y for v in o.data.vertices); zs = sorted(v.co.z for v in o.data.vertices); n = len(zs); s = length / (xs[-1] - xs[0]); low = zs[int(n * 0.0005)]
    o.data.transform(Matrix.Scale(s, 4) @ Matrix.Translation((-(xs[0] + xs[-1]) / 2, -(ys[0] + ys[-1]) / 2, -low))); o.name = o.data.name = "car_" + k; o.location = (0, 0, 0)
    area = {}
    for p in o.data.polygons: area[p.material_index] = area.get(p.material_index, 0) + p.area
    info = []
    for i, a in sorted(area.items(), key=lambda t: -t[1])[:7]:
        m = o.data.materials[i]; b = next((q for q in m.node_tree.nodes if q.type == "BSDF_PRINCIPLED"), None) if m and m.use_nodes else None; c = b.inputs["Base Color"] if b else None; info.append((m.name if m else None, round(a, 1), "picture" if c and c.links else [round(x, 2) for x in c.default_value[:3]] if c else None))
    print("CAR", k, "scale", round(s, 4), "wide", round((ys[-1] - ys[0]) * s, 2), "high", round((zs[-1] - low) * s, 2), "below ground", round((low - zs[0]) * s, 3), "faces", len(o.data.polygons), info, flush=True); keep.add(o)
bpy.ops.file.pack_all(); bpy.data.libraries.write(D + "/cars.blend", keep, compress=True); print("CAR library", round(os.path.getsize(D + "/cars.blend") / 1e6), "MB")
