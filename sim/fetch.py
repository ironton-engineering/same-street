"""Free CC0 materials, skies and plants from polyhaven.com for the simulated scenes. They are only used to measure the engine, never inside the game.
python sim/fetch.py"""
import concurrent.futures as cf, json, os, urllib.request as u
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out/assets")
TEX = ("asphalt_02 worn_asphalt concrete_pavement concrete_pavement_02 brick_pavement_02 herringbone_pavement pavement_03 white_stucco yellow_plaster painted_plaster_wall grey_plaster_02 "
       "red_plaster_weathered blue_plaster_weathered beige_wall_001 large_sandstone_blocks_01 white_sandstone_blocks_02 brick_wall_001 factory_brick red_brick_03 palm_tree_bark bark_platanus "
       "concrete_wall_008 painted_metal_shutter").split()
SKY = "kloofendal_48d_partly_cloudy_puresky kloofendal_overcast_puresky kloofendal_43d_clear_puresky".split()
MODEL = ("jacaranda_tree island_tree_01 island_tree_03 outdoor_table_chair_set_01 planter_box_01 covered_car fire_hydrant potted_plant_04 modular_street_seating "
         "cardboard_box_01 trashbag metal_trash_can utility_box_01 utility_box_02 water_manhole_cover standing_chalkboard_01 plastic_crate_01 potted_plant_01 shrub_02 security_light street_lamp_01 modular_electric_cables concrete_road_barrier").split()


def get(url): return u.urlopen(u.Request(url, headers={"User-Agent": "blender-sim"}), timeout=120).read()


def save(url, path):
    if os.path.exists(path): return
    os.makedirs(os.path.dirname(path), exist_ok=True); b = get(url); open(path + ".part", "wb").write(b); os.replace(path + ".part", path)


def one(kind, name):
    try:
        f = json.loads(get(f"https://api.polyhaven.com/files/{name}"))
        if kind == "tex":
            for k, n in (("Diffuse", "diff"), ("nor_gl", "nor"), ("Rough", "rough")): save(f[k]["2k"]["jpg"]["url"], f"{OUT}/{name}/{n}.jpg")
        elif kind == "sky": save(f["hdri"]["4k"]["exr"]["url"], f"{OUT}/{name}.exr")
        else:
            b = f["blend"]["1k"]["blend"]; save(b["url"], f"{OUT}/{name}/{name}.blend")
            for p, i in b.get("include", {}).items(): save(i["url"], f"{OUT}/{name}/{p}")
        return name + " ok"
    except Exception as e: return f"{name} FAILED {e!r}"


if __name__ == "__main__":
    with cf.ThreadPoolExecutor(8) as ex:
        for r in ex.map(lambda a: one(*a), [("tex", t) for t in TEX] + [("sky", s) for s in SKY] + [("model", m) for m in MODEL]): print(r, flush=True)
