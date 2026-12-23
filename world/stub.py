"""Minimal 1-street + 1-enterable-room + hinged-door stub world so neural/ can build against real CUDA bundles.

Generates a clean deterministic world record into `specs/stub_world/` using the exact same
GeometryBuilder and WorldRecord format as the full compiled districts.
"""

from __future__ import annotations

import math
from pathlib import Path

from .schema import (
    Building,
    DistrictMeta,
    Door,
    DynamicAgent,
    GeometryBuilder,
    LightSource,
    PlayerState,
    WorldRecord,
    Zone,
)


def build_stub_world(out_dir: str | Path = "/home/ironton/coding/same-street/specs/stub_world") -> Path:
    gb = GeometryBuilder()

    # --- Zones ---
    # Street runs along X in [-20, 20], Y in [-8, 8]. Shop sits north of the sidewalk: X in [-5, 5], Y in [8, 16].
    street_zone = Zone(
        zone_id=1,
        name="stub_tram_street",
        kind="exterior",
        polygon_2d=[[-20.0, -8.0], [20.0, -8.0], [20.0, 8.0], [-20.0, 8.0]],
        floor_z=0.0,
        ceiling_z=100.0,
        caption="Wet brick industrial street under overcast northern sky, granite kerbs, stone flagstones, overhead tram wires.",
        ambient_rgb=[0.55, 0.59, 0.64],
    )
    shop_zone = Zone(
        zone_id=2,
        name="stub_hardware_shop",
        kind="interior",
        parent_building_id=1,
        polygon_2d=[[-4.7, 8.3], [4.7, 8.3], [4.7, 15.7], [-4.7, 15.7]],
        floor_z=0.0,
        ceiling_z=3.4,
        caption="Warm dimly lit old hardware shop interior with timber shelves, counter, paint tins, and worn floorboards.",
        ambient_rgb=[0.35, 0.30, 0.24],
    )
    zones = [street_zone, shop_zone]

    # --- Buildings ---
    shop_bldg = Building(
        building_id=1,
        name="bldg_hardware_shop",
        footprint_2d=[[-5.0, 8.0], [5.0, 8.0], [5.0, 16.0], [-5.0, 16.0]],
        base_z=0.0,
        height=8.5,
        enterable=True,
        caption="Three-storey dark red brick Victorian shopfront with timber fascia and slate roof.",
        interior_zone_ids=[2],
    )
    opposite_bldg = Building(
        building_id=2,
        name="bldg_opposite_mill",
        footprint_2d=[[-14.0, -16.0], [14.0, -16.0], [14.0, -8.0], [-14.0, -8.0]],
        base_z=0.0,
        height=11.0,
        enterable=False,
        caption="Weathered Victorian brick textile mill with tall arched factory windows and iron drainpipes.",
    )
    west_bldg = Building(
        building_id=3,
        name="bldg_west_row",
        footprint_2d=[[-18.0, 8.0], [-5.0, 8.0], [-5.0, 16.0], [-18.0, 16.0]],
        base_z=0.0,
        height=8.0,
        enterable=False,
        caption="Terraced soot-darkened red brick rowhouse with shuttered ground-floor windows.",
    )
    east_bldg = Building(
        building_id=4,
        name="bldg_east_row",
        footprint_2d=[[5.0, 8.0], [18.0, 8.0], [18.0, 16.0], [5.0, 16.0]],
        base_z=0.0,
        height=9.0,
        enterable=False,
        caption="Corner stone-trimmed brick tenement with iron railings and weathered shop blinds.",
    )
    buildings = [shop_bldg, opposite_bldg, west_bldg, east_bldg]

    # --- Street surfaces ---
    road_inst = gb.alloc_instance(
        "street_roadway",
        "road_surface",
        zone_id=1,
        caption="Damp dark grey asphalt street with shallow rain sheen and inset steel tram rails.",
        solid=False,
    )
    gb.add_quad(road_inst, [-20.0, -4.5, 0.0], [20.0, -4.5, 0.0], [20.0, 4.5, 0.0], [-20.0, 4.5, 0.0])

    north_walk = gb.alloc_instance(
        "north_sidewalk",
        "ground_walkable",
        zone_id=1,
        caption="Rain-slicked yorkstone flagstone pavement with granite kerb outside the hardware shop.",
        solid=False,
    )
    gb.add_quad(north_walk, [-20.0, 4.5, 0.02], [20.0, 4.5, 0.02], [20.0, 8.0, 0.02], [-20.0, 8.0, 0.02])

    south_walk = gb.alloc_instance(
        "south_sidewalk",
        "ground_walkable",
        zone_id=1,
        caption="Weathered stone flagstone pavement along the brick mill wall.",
        solid=False,
    )
    gb.add_quad(south_walk, [-20.0, -8.0, 0.02], [20.0, -8.0, 0.02], [20.0, -4.5, 0.02], [-20.0, -4.5, 0.02])

    # --- Enterable Hardware Shop shell (strictly inside footprint [-5,5]x[8,16]) ---
    # South facade along y=8.0 from x=-5 to x=5, with door opening s in [4.2, 5.4] (world x in [-0.8, 0.4])
    # and display window opening s in [6.2, 9.0] (world x in [1.2, 4.0], z in [0.9, 2.5])
    shop_walls = gb.alloc_instance(
        "hardware_shop_walls",
        "wall_exterior",
        zone_id=2,
        caption="Dark red brick Victorian shopfront facade outside, aged cream plaster and timber panelling inside.",
        solid=True,
    )
    gb.add_wall_segment(
        shop_walls,
        (-5.0, 8.15),
        (5.0, 8.15),
        0.0,
        3.4,
        thickness=0.30,
        openings=[
            {"s0": 4.2, "s1": 5.4, "z0": 0.0, "z1": 2.25},  # front door opening
            {"s0": 6.2, "s1": 9.0, "z0": 0.9, "z1": 2.55},  # shop display window
        ],
        out_class="wall_exterior",
        in_class="wall_interior",
    )
    # Upper facade above ground floor (solid brick z in [3.4, 8.5])
    gb.add_box(shop_walls, [-5.0, 8.0, 3.4], [5.0, 16.0, 8.5], add_collider=False)
    # West, North, East interior/exterior ground walls
    gb.add_wall_segment(shop_walls, (-4.85, 16.0), (-4.85, 8.0), 0.0, 3.4, thickness=0.30, out_class="wall_exterior", in_class="wall_interior")
    gb.add_wall_segment(shop_walls, (5.0, 15.85), (-5.0, 15.85), 0.0, 3.4, thickness=0.30, out_class="wall_exterior", in_class="wall_interior")
    gb.add_wall_segment(shop_walls, (4.85, 8.0), (4.85, 16.0), 0.0, 3.4, thickness=0.30, out_class="wall_exterior", in_class="wall_interior")

    # Shop interior floor and ceiling
    shop_floor = gb.alloc_instance(
        "hardware_shop_floor",
        "floor_interior",
        zone_id=2,
        caption="Scuffed oiled pine floorboards dusted with sawdust inside the hardware shop.",
        solid=False,
    )
    gb.add_quad(shop_floor, [-4.8, 8.2, 0.01], [4.8, 8.2, 0.01], [4.8, 15.8, 0.01], [-4.8, 15.8, 0.01])

    shop_ceil = gb.alloc_instance(
        "hardware_shop_ceiling",
        "ceiling_interior",
        zone_id=2,
        caption="Aged off-white plaster ceiling with dark timber beams and pendant lamp cords.",
        solid=False,
    )
    gb.add_quad(shop_ceil, [-4.8, 15.8, 3.38], [4.8, 15.8, 3.38], [4.8, 8.2, 3.38], [-4.8, 8.2, 3.38])

    # Shop window glass pane (solid so player cannot walk through window)
    win_inst = gb.alloc_instance(
        "hardware_shop_window",
        "window",
        zone_id=1,
        caption="Timber-framed shop display window showing brass fittings and hand tools behind rain-speckled glass.",
        solid=True,
    )
    gb.add_box(win_inst, [1.2, 8.12, 0.9], [4.0, 8.18, 2.55], add_collider=True)

    # --- Hinged openable front door (dynamic instance!) ---
    # Opening is x in [-0.8, 0.4] at y=8.15. Hinge at (-0.8, 8.15, 0.0), closed_yaw=0 (+X), opens inward (+Y, open_sign=+1)
    door_w, door_h, door_t = 1.18, 2.22, 0.06
    door_inst = gb.alloc_instance(
        "door_hardware_front",
        "door_openable",
        zone_id=1,
        caption="Weathered dark green painted timber shop door with brass handle and frosted upper glass panel.",
        is_dynamic=True,
        solid=True,
    )
    # Local door box: hinge along x=0, leaf spans x in [0, door_w], y in [-t/2, t/2], z in [0, door_h]
    gb.add_box(door_inst, [0.0, -0.5 * door_t, 0.0], [door_w, 0.5 * door_t, door_h], add_collider=False)
    front_door = Door(
        door_id=1,
        instance_id=door_inst.instance_id,
        name="hardware_front_door",
        zone_a=1,
        zone_b=2,
        hinge_pos=[-0.79, 8.15, 0.02],
        width=door_w,
        height=door_h,
        thickness=door_t,
        closed_yaw=0.0,
        open_sign=1.0,
        max_open_angle=1.65,
        open_angle=0.0,
        target_angle=0.0,
        locked=False,
        caption=door_inst.caption,
    )
    door_inst.transform = front_door.current_transform().tolist()

    # --- Shop sign & interior proxy props ---
    sign_inst = gb.alloc_instance(
        "sign_hardware_fascia",
        "sign_proxy",
        zone_id=1,
        caption="Hand-painted dark green enamel fascia sign reading 'KESTREL & SONS IRONMONGERS' in faded gold serif lettering.",
        solid=False,
        p2_object_id="P2_01",
    )
    gb.add_box(sign_inst, [-4.2, 7.82, 2.75], [4.2, 7.98, 3.32], add_collider=False)

    counter_inst = gb.alloc_instance(
        "hardware_service_counter",
        "furniture_proxy",
        zone_id=2,
        caption="Long worn oak shop counter with brass vintage cash till, brown twine spool, and brass scale.",
        solid=True,
        p2_object_id="P2_02",
    )
    gb.add_box(counter_inst, [-3.8, 13.0, 0.01], [0.8, 13.85, 0.98], add_collider=True)

    shelf_inst = gb.alloc_instance(
        "hardware_paint_shelf",
        "furniture_proxy",
        zone_id=2,
        caption="Floor-to-ceiling wooden shelving unit packed with colourful tins of gloss paint, brushes, and boxes of brass screws.",
        solid=True,
        p2_object_id="P2_03",
    )
    gb.add_box(shelf_inst, [3.95, 9.6, 0.01], [4.65, 14.8, 2.45], add_collider=True)

    # --- Surrounding closed buildings so street feels enclosed ---
    for bldg in (opposite_bldg, west_bldg, east_bldg):
        xs = [p[0] for p in bldg.footprint_2d]
        ys = [p[1] for p in bldg.footprint_2d]
        bi = gb.alloc_instance(bldg.name, "wall_exterior", zone_id=1, caption=bldg.caption, solid=True)
        gb.add_box(bi, [min(xs), min(ys), bldg.base_z], [max(xs), max(ys), bldg.base_z + bldg.height], add_collider=True)

    # --- Natural end barriers for stub street ---
    west_bar = gb.alloc_instance(
        "stub_west_barrier",
        "boundary_barrier",
        zone_id=1,
        caption="Low stone parapet wall overlooking the misty river embankment.",
        solid=True,
    )
    gb.add_box(west_bar, [-20.5, -8.0, 0.0], [-19.8, 8.0, 1.3], add_collider=True)

    east_bar = gb.alloc_instance(
        "stub_east_barrier",
        "boundary_barrier",
        zone_id=1,
        caption="Brick railway viaduct arch crossing the end of the street.",
        solid=True,
    )
    gb.add_box(east_bar, [19.8, -8.0, 0.0], [20.8, 8.0, 7.5], add_collider=True)

    # --- Overhead tram wire proxy ---
    wire_inst = gb.alloc_instance(
        "stub_tram_wire",
        "overhead_structure",
        zone_id=1,
        caption="Dark steel overhead tram catenary wire spanning the length of Tram Street.",
        solid=False,
    )
    gb.add_box(wire_inst, [-20.0, -0.04, 5.8], [20.0, 0.04, 5.88], add_collider=False)

    # --- Interior warm ceiling light fixture ---
    lamp_inst = gb.alloc_instance(
        "shop_pendant_lamp",
        "light_fixture",
        zone_id=2,
        caption="Enamel industrial pendant lamp glowing with warm tungsten light above the hardware counter.",
        solid=False,
    )
    gb.add_box(lamp_inst, [-0.3, 11.7, 2.85], [0.3, 12.3, 3.05], add_collider=False)

    # --- Dynamic pedestrian walking along south sidewalk ---
    ped_inst = gb.alloc_instance(
        "pedestrian_stub_1",
        "pedestrian",
        zone_id=1,
        caption="Pedestrian in a dark wool raincoat walking steadily along the damp stone pavement.",
        is_dynamic=True,
        solid=False,
    )
    # Local pedestrian proxy centered at feet (0, 0, 0)
    gb.add_box(ped_inst, [-0.22, -0.22, 0.0], [0.22, 0.22, 1.72], add_collider=False)
    ped_agent = DynamicAgent(
        agent_id=1,
        instance_id=ped_inst.instance_id,
        kind="pedestrian",
        waypoints=[[-14.0, -6.2, 0.02], [14.0, -6.2, 0.02]],
        speed=1.35,
        phase=4.0,
        closed_loop=False,
        radius=0.30,
        height=1.72,
        caption=ped_inst.caption,
    )
    ped_inst.transform = ped_agent.current_transform().tolist()

    # --- Lights ---
    lights = [
        LightSource(
            light_id=1,
            zone_id=1,
            kind="directional",
            pos_or_dir=[0.35, -0.45, 0.82],
            color_rgb=[0.88, 0.91, 0.96],
            intensity=0.68,
            radius=1000.0,
        ),
        LightSource(
            light_id=2,
            zone_id=2,
            kind="point",
            pos_or_dir=[0.0, 12.0, 2.75],
            color_rgb=[1.0, 0.84, 0.62],
            intensity=2.4,
            radius=9.5,
        ),
        LightSource(
            light_id=3,
            zone_id=2,
            kind="point",
            pos_or_dir=[-2.5, 10.5, 2.75],
            color_rgb=[1.0, 0.82, 0.58],
            intensity=1.6,
            radius=7.5,
        ),
    ]

    static_mesh, dynamic_mesh = gb.finalize()

    meta = DistrictMeta(
        name="calder_bend_stub",
        style_prompt="Wet overcast northern industrial river city, red brick Victorian shops, granite kerbs, moody natural daylight.",
        weather="light_drizzle_overcast",
        time_of_day="late_morning_overcast",
        ambient_sky_rgb=[0.56, 0.60, 0.65],
        sun_direction=[0.35, -0.45, 0.82],
        sun_rgb=[0.88, 0.91, 0.96],
        sun_intensity=0.68,
        bounds_xy=[-20.0, -16.0, 20.0, 16.0],
    )

    # Spawn player on Tram Street facing North (+Y, yaw=pi/2) toward the hardware shop front door!
    player = PlayerState(pos=[0.0, 2.0, 0.0], yaw=math.pi * 0.5, pitch=0.0)

    record = WorldRecord(
        meta=meta,
        player=player,
        zones=zones,
        buildings=buildings,
        instances=gb.instances,
        surfaces=gb.surfaces,
        doors=[front_door],
        lights=lights,
        agents=[ped_agent],
        static_colliders=gb.static_colliders,
        static_mesh=static_mesh,
        dynamic_mesh=dynamic_mesh,
    )
    return record.save(out_dir)


if __name__ == "__main__":
    p = build_stub_world()
    print(f"Stub world written to {p}")
