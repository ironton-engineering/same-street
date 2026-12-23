"""Generic offline Text -> Relational Architectural IR -> WorldRecord compiler (E1 / E2).

Compiles ANY district specification directory containing:
  - `description.md` (pure natural-language prose, zero coordinates)
  - optional `p2_objects.json` (fixed landmark/object list, zero coordinates)
  - optional `references/*.png` (original reference images)

Supports two offline extraction backends producing the EXACT SAME domain-agnostic `DistrictIR`:
  1. Optional local OpenAI-compatible offline LLM endpoint (`--llm-url`) with JSON schema extraction.
  2. Deterministic domain-agnostic Markdown + NLP structural prose parser (zero GPU needed, 100% offline).

Zero district-specific code: compiling Calder Bend, Saffron Wells, or any third unseen district
executes the exact same code path.
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
from pathlib import Path
from typing import Any

from .schema import CLASS_TO_ID, WorldRecord
from .solver import (
    BoundarySpec,
    DistrictIR,
    EnterableBuildingSpec,
    ObjectSpec,
    RoomSpec,
    solve_district,
)


def _slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return s or "unnamed"


def _split_sections(md: str) -> dict[str, str]:
    sections: dict[str, str] = {"_preamble": ""}
    cur = "_preamble"
    for line in md.splitlines():
        m = re.match(r"^##\s+(.+?)\s*$", line)
        if m:
            cur = m.group(1).strip().lower()
            sections[cur] = ""
        else:
            sections[cur] = sections.get(cur, "") + line + "\n"
    return sections


def _find_section(sections: dict[str, str], keywords: tuple[str, ...]) -> str:
    for title, body in sections.items():
        if any(k in title for k in keywords):
            return body
    return ""


def _parse_atmosphere(atm_text: str) -> dict[str, Any]:
    low = atm_text.lower()
    # Infer physically consistent lighting & atmosphere strictly from descriptive prose cues
    is_arid_sun = any(k in low for k in ("midday sun", "fierce", "arid", "desert", "sun-drenched", "harsh", "cobalt"))
    is_night = any(k in low for k in ("night", "midnight", "neon", "moonlight"))
    is_dusk = any(k in low for k in ("dusk", "sunset", "twilight", "golden hour"))
    is_rain = any(k in low for k in ("drizzle", "rain", "wet", "overcast", "mist"))

    if is_night:
        return {
            "weather": "clear_night" if not is_rain else "rainy_night",
            "time_of_day": "night",
            "ambient_sky_rgb": [0.14, 0.17, 0.24],
            "sun_direction": [-0.25, 0.35, 0.90],
            "sun_rgb": [0.35, 0.42, 0.58],
            "sun_intensity": 0.28,
        }
    if is_arid_sun:
        return {
            "weather": "clear_arid_sun",
            "time_of_day": "midday",
            "ambient_sky_rgb": [0.58, 0.72, 0.92],
            "sun_direction": [0.22, -0.32, 0.92],
            "sun_rgb": [1.0, 0.96, 0.86],
            "sun_intensity": 1.25,
        }
    if is_dusk:
        return {
            "weather": "clear_dusk" if not is_rain else "wet_dusk",
            "time_of_day": "dusk",
            "ambient_sky_rgb": [0.46, 0.40, 0.52],
            "sun_direction": [-0.72, -0.35, 0.32],
            "sun_rgb": [1.0, 0.68, 0.42],
            "sun_intensity": 0.95,
        }
    # Default cool overcast / temperate daylight
    return {
        "weather": "light_drizzle_overcast" if is_rain else "overcast_daylight",
        "time_of_day": "late_morning_overcast",
        "ambient_sky_rgb": [0.56, 0.60, 0.65],
        "sun_direction": [0.35, -0.45, 0.82],
        "sun_rgb": [0.88, 0.91, 0.96],
        "sun_intensity": 0.68,
    }


def _parse_boundaries(bound_text: str) -> dict[str, BoundarySpec]:
    out: dict[str, BoundarySpec] = {}
    for line in bound_text.splitlines():
        m = re.match(r"^\s*[-*]\s+\*\*(.+?)\*\*\s*:?\s*(.*)$", line)
        if not m:
            continue
        header = m.group(1).strip()
        body = m.group(2).strip()
        full = f"{header}: {body}".strip(": ")
        low = full.lower()

        # Infer edge direction
        if "west" in header.lower():
            edge = "west"
        elif "east" in header.lower():
            edge = "east"
        elif "north" in header.lower():
            edge = "north"
        elif "south" in header.lower():
            edge = "south"
        else:
            edge = "west" if "west" not in out else "east"

        # Infer physical natural barrier archetype
        if any(k in low for k in ("river", "canal", "harbour", "harbor", "sea", "quay", "water")):
            kind = "water_channel"
            height = 1.15
        elif any(k in low for k in ("canyon", "cliff", "gorge", "precipice", "chasm")):
            kind = "cliff_drop"
            height = 1.15
        else:
            kind = "high_wall_viaduct"
            hm = re.search(r"(\d+(?:\.\d+)?)\s*[- ]?metre", low)
            height = float(hm.group(1)) if hm else 7.0

        name = _slugify(header.split("—")[-1] if "—" in header else header)
        out[edge] = BoundarySpec(edge=edge, kind=kind, name=name, caption=full, height=height)
    return out


def _parse_numbered_items(text: str) -> list[tuple[str, str]]:
    """Extract numbered Markdown items `1. **Title (notes):** body...` including indented sub-bullets."""
    items: list[tuple[str, str]] = []
    cur_title: str | None = None
    cur_body: list[str] = []
    for line in text.splitlines():
        m = re.match(r"^\s*\d+\.\s+\*\*(.+?)\*\*\s*:?\s*(.*)$", line)
        if m:
            if cur_title is not None:
                items.append((cur_title, " ".join(cur_body).strip()))
            cur_title = m.group(1).strip().rstrip(":")
            cur_body = [m.group(2).strip()] if m.group(2).strip() else []
        elif cur_title is not None and line.strip():
            cur_body.append(line.strip().lstrip("-* "))
    if cur_title is not None:
        items.append((cur_title, " ".join(cur_body).strip()))
    return items


def _extract_word_number(text: str) -> float | None:
    words = {
        "six": 6.0, "seven": 7.0, "eight": 8.0, "nine": 9.0,
        "ten": 10.0, "eleven": 11.0, "twelve": 12.0, "fourteen": 14.0,
    }
    low = text.lower()
    m = re.search(r"(\d+(?:\.\d+)?)\s*[- ]?metre[- ]wide", low)
    if m:
        return float(m.group(1))
    for w, val in words.items():
        if f"{w}-metre" in low or f"{w} metre" in low:
            return val
    return None


def _parse_streets(street_text: str) -> list[StreetSpec]:
    from .solver import StreetSpec

    raw_items = _parse_numbered_items(street_text)
    streets: list[StreetSpec] = []
    default_widths = [11.0, 9.0, 8.0, 7.5]

    for idx, (title, body) in enumerate(raw_items[:4]):
        clean_name = re.sub(r"\s*\(.*?\)\s*", "", title).strip()
        slug = _slugify(clean_name)
        full = f"{title}: {body}"
        low = full.lower()

        w_num = _extract_word_number(full)
        if w_num is None:
            if any(k in low for k in ("narrow", "alley", "lane")):
                w_num = 7.2
            else:
                w_num = default_widths[idx]

        is_road = any(k in low for k in ("asphalt", "tram", "tarmac", "road", "traffic", "car", "van"))
        has_slope = any(k in low for k in ("steep", "climb", "climbs", "stepped", "steps", "descend", "slope"))

        if any(k in low for k in ("tram wire", "catenary", "overhead wire", "overhead tram")):
            oh_kind = "wires"
            oh_cap = f"Dark steel overhead suspension and catenary wires spanning {clean_name}."
        elif any(k in low for k in ("canop", "cloth", "fabric", "awning", "shade canop", "lantern")):
            oh_kind = "canopies"
            oh_cap = f"Suspended woven textile shade canopies strung overhead across {clean_name}."
        else:
            oh_kind = "none"
            oh_cap = ""

        streets.append(
            StreetSpec(
                index=idx,
                slug=slug,
                name=clean_name,
                width=w_num,
                is_road=is_road,
                has_slope=has_slope,
                overhead_kind=oh_kind,
                overhead_caption=oh_cap,
                caption=body or title,
            )
        )

    # Guarantee 4 loop streets if prose listed fewer
    while len(streets) < 4:
        i = len(streets)
        streets.append(
            StreetSpec(
                index=i,
                slug=f"street_{i+1}",
                name=f"Street {i+1}",
                width=default_widths[i],
                is_road=(i == 0),
                has_slope=False,
                overhead_kind="none",
                overhead_caption="",
                caption=f"Connecting street {i+1} closing the district block loop.",
            )
        )
    return streets


def _parse_enterable_buildings(
    interiors_text: str,
    streets: list[StreetSpec],
    objects: list[ObjectSpec],
) -> list[EnterableBuildingSpec]:
    raw_items = _parse_numbered_items(interiors_text)
    object_zone_slugs = {o.zone_slug for o in objects}

    def best_room_slug(title: str, body: str) -> str:
        """Align room slug cleanly with any matching zone name referenced in p2_objects.json."""
        low_t = (title + " " + body).lower()
        # Check direct substring match against object zone slugs (excluding exterior streets)
        street_slugs = {s.slug for s in streets}
        cand_slugs = [z for z in object_zone_slugs if z not in street_slugs]
        for cs in sorted(cand_slugs, key=lambda z: (-len(z), z)):
            words = cs.split("_")
            if all(w in low_t for w in words):
                return cs
        # Fallback: first parenthetical phrase or cleaned title
        m = re.search(r"\(([^,)]+)", title)
        if m:
            return _slugify(m.group(1))
        return _slugify(title)

    def infer_light(text: str) -> tuple[list[float], float]:
        low = text.lower()
        if any(k in low for k in ("fluorescent", "cool-white", "bright")):
            return [0.92, 0.96, 1.0], 2.5
        if any(k in low for k in ("hearth", "forge", "lantern", "amber", "warm", "tungsten")):
            return [1.0, 0.83, 0.60], 2.4
        return [0.98, 0.88, 0.72], 2.2

    def infer_street_idx(title: str, body: str, fallback: int) -> int:
        low = (title + " " + body).lower()
        for st in streets:
            if st.name.lower() in low or st.slug.replace("_", " ") in low:
                return st.index
        return fallback % 4

    top_buildings: list[EnterableBuildingSpec] = []
    pending_nested: list[tuple[RoomSpec, str]] = []

    for title, body in raw_items:
        full = f"{title}: {body}"
        low = full.lower()
        rslug = best_room_slug(title, body)
        clean_name = re.sub(r"\s*\(.*?\)\s*", "", title).strip()
        lrgb, lint = infer_light(full)

        is_nested = any(k in low for k in ("nested inside", "rear corner of", "rear of ", "interior door", "accessed through"))
        if is_nested and top_buildings:
            # A nested title also contains the name of its parent shop.
            for zone in sorted(object_zone_slugs):
                if zone not in {b.main_room.slug for b in top_buildings} and zone.replace("_", " ") in title.lower():
                    rslug = zone
                    break
            n_room = RoomSpec(
                slug=rslug,
                name=clean_name,
                caption=body,
                light_rgb=lrgb,
                light_intensity=lint,
                is_nested=True,
                parent_room_slug=top_buildings[-1].main_room.slug,
                door_caption=f"Hinged interior wooden door leading into {clean_name}.",
            )
            pending_nested.append((n_room, low))
        else:
            s_idx = infer_street_idx(title, body, len(top_buildings))
            main_room = RoomSpec(
                slug=rslug,
                name=clean_name,
                caption=body,
                light_rgb=lrgb,
                light_intensity=lint,
                is_nested=False,
            )
            top_buildings.append(
                EnterableBuildingSpec(
                    slug=rslug,
                    name=clean_name,
                    street_index=s_idx,
                    facade_caption=f"Ground-floor storefront of {clean_name}. {body[:240]}",
                    door_caption=f"Hinged openable entrance door to {clean_name}.",
                    window_caption=f"Front display window of {clean_name}.",
                    height=8.4 + 0.5 * (len(top_buildings) % 3),
                    main_room=main_room,
                    nested_room=None,
                )
            )

    # Attach nested rooms to their matching parent building
    for n_room, low in pending_nested:
        attached = False
        for tb in top_buildings:
            if tb.nested_room is None and (
                tb.name.lower() in low or tb.slug.replace("_", " ") in low or tb.main_room.slug == n_room.parent_room_slug
            ):
                tb.nested_room = n_room
                attached = True
                break
        if not attached and top_buildings:
            top_buildings[0].nested_room = n_room

    return top_buildings


def parse_district_ir_from_prose(spec_dir: Path) -> DistrictIR:
    """Domain-agnostic deterministic compiler from `description.md` + `p2_objects.json` -> DistrictIR."""
    desc_path = spec_dir / "description.md"
    if not desc_path.exists():
        raise FileNotFoundError(f"Missing district description: {desc_path}")
    md = desc_path.read_text(encoding="utf-8")
    sections = _split_sections(md)

    # District title from H1 heading
    h1 = re.search(r"^#\s+(.+?)\s*$", md, re.MULTILINE)
    raw_title = h1.group(1).split("—")[0].strip() if h1 else spec_dir.name
    district_name = _slugify(raw_title)

    # Load P2 objects if present
    objects: list[ObjectSpec] = []
    p2_path = spec_dir / "p2_objects.json"
    if p2_path.exists():
        raw_p2 = json.loads(p2_path.read_text(encoding="utf-8"))
        for item in raw_p2.get("objects", []):
            cls = item.get("class", "fixture_proxy")
            if cls not in CLASS_TO_ID:
                cls = "fixture_proxy"
            objects.append(
                ObjectSpec(
                    id=str(item["id"]),
                    name=str(item["name"]),
                    zone_slug=_slugify(str(item["zone"])),
                    class_name=cls,
                    placement=str(item.get("placement", "")),
                    caption=str(item["caption"]),
                    tags=list(item.get("tags", [])),
                )
            )

    atm_text = _find_section(sections, ("atmosphere", "light", "weather", "setting")) or sections["_preamble"]
    bound_text = _find_section(sections, ("boundar", "edge"))
    street_text = _find_section(sections, ("street", "topology", "loop"))
    interiors_text = _find_section(sections, ("enterable", "interior", "door"))
    living_text = _find_section(sections, ("living", "pedestrian", "traffic"))

    atm = _parse_atmosphere(atm_text)
    boundaries = _parse_boundaries(bound_text)
    streets = _parse_streets(street_text)
    enterable = _parse_enterable_buildings(interiors_text, streets, objects)

    # Extract concise visual style prompt from Atmosphere section (enough room for materials + sky/weather/shadows)
    style_prompt = " ".join(line.strip() for line in atm_text.splitlines() if line.strip())[:700]
    living_low = living_text.lower()
    has_vehicles = any(k in living_low for k in ("van", "sedan", "car", "traffic", "cart", "vehicle"))

    ped_caption = "Local pedestrian walking steadily along the street."
    veh_caption = ""
    for line in living_text.splitlines():
        s = line.strip().lstrip("-* ")
        if not s:
            continue
        sl = s.lower()
        if re.search(r"\b(?:pedestrian|pedestrians|resident|residents|shopper|shoppers|diner|diners|stroll|strolls|walking)\b", sl):
            ped_caption = s
        elif re.search(r"\b(?:van|vans|sedan|sedans|hatchback|hatchbacks|car|cars|cart|carts|vehicle|vehicles|traffic)\b", sl):
            veh_caption = s

    # Collect original reference images
    ref_dir = spec_dir / "references"
    refs = sorted(str(p.relative_to(spec_dir)) for p in ref_dir.glob("*.png")) if ref_dir.exists() else []

    return DistrictIR(
        name=district_name,
        style_prompt=style_prompt,
        weather=atm["weather"],
        time_of_day=atm["time_of_day"],
        ambient_sky_rgb=atm["ambient_sky_rgb"],
        sun_direction=atm["sun_direction"],
        sun_rgb=atm["sun_rgb"],
        sun_intensity=atm["sun_intensity"],
        filler_facade_caption=f"Weathered architectural building facade matching {raw_title}: {style_prompt[:180]}",
        filler_locked_door_caption=f"Locked solid street-level building door in {raw_title}.",
        ground_walkable_caption=f"Walkable street paving matching {raw_title}: {style_prompt[:140]}",
        road_surface_caption=f"Street roadway surface matching {raw_title}: {style_prompt[:140]}",
        roof_caption=f"Roofline matching {raw_title}.",
        boundaries=boundaries,
        streets=streets,
        enterable_buildings=enterable,
        objects=objects,
        pedestrian_caption=ped_caption,
        pedestrian_count=6,
        vehicle_caption=veh_caption or f"Slow-moving local vehicle in {raw_title}.",
        vehicle_count=2 if has_vehicles else 0,
        reference_images=refs,
        source_spec=str(spec_dir),
    )


def enrich_ir_with_local_llm(ir: DistrictIR, desc_text: str, llm_url: str, model: str = "default") -> DistrictIR:
    """Optional offline local LLM enrichment (e.g. local OpenAI-compatible server) for richer captions/lighting."""
    prompt = (
        "Extract lighting RGB (0..1), sun direction unit vector [x,y,z] with z>0, and concise architectural "
        "facade/paving captions from the district description below. Return strict JSON with keys: "
        "ambient_sky_rgb, sun_direction, sun_rgb, sun_intensity, filler_facade_caption, ground_walkable_caption.\n\n"
        + desc_text[:3000]
    )
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        llm_url.rstrip("/") + "/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"]
    parsed = json.loads(content)
    for k in ("ambient_sky_rgb", "sun_direction", "sun_rgb"):
        if k in parsed and isinstance(parsed[k], list) and len(parsed[k]) == 3:
            setattr(ir, k, [float(v) for v in parsed[k]])
    if "sun_intensity" in parsed:
        ir.sun_intensity = float(parsed["sun_intensity"])
    if "filler_facade_caption" in parsed:
        ir.filler_facade_caption = str(parsed["filler_facade_caption"])
    if "ground_walkable_caption" in parsed:
        ir.ground_walkable_caption = str(parsed["ground_walkable_caption"])
    return ir


def compile_district(
    spec_dir: str | Path,
    out_dir: str | Path | None = None,
    llm_url: str | None = None,
    llm_model: str = "default",
) -> tuple[Path, WorldRecord]:
    """Compile any district spec directory into a verified, saved WorldRecord."""
    sdir = Path(spec_dir).resolve()
    ir = parse_district_ir_from_prose(sdir)
    if llm_url:
        desc_text = (sdir / "description.md").read_text(encoding="utf-8")
        ir = enrich_ir_with_local_llm(ir, desc_text, llm_url=llm_url, model=llm_model)
    record = solve_district(ir)
    target = Path(out_dir) if out_dir is not None else (sdir / "compiled_world")
    saved = record.save(target)
    return saved, record


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile a Same Street district spec into a WorldRecord.")
    parser.add_argument("spec_dir", help="Path to district spec folder containing description.md")
    parser.add_argument("--out", default=None, help="Output directory (defaults to <spec_dir>/compiled_world)")
    parser.add_argument("--llm-url", default=None, help="Optional local offline OpenAI-compatible LLM server URL")
    parser.add_argument("--llm-model", default="default", help="Local LLM model identifier")
    args = parser.parse_args()

    out_path, rec = compile_district(args.spec_dir, out_dir=args.out, llm_url=args.llm_url, llm_model=args.llm_model)
    p2_cnt = sum(1 for i in rec.instances if i.p2_object_id is not None)
    print(
        f"Compiled '{rec.meta.name}' -> {out_path}\n"
        f"  zones={len(rec.zones)} buildings={len(rec.buildings)} doors={len(rec.doors)} "
        f"p2_objects={p2_cnt} agents={len(rec.agents)} lights={len(rec.lights)}\n"
        f"  static_tris={len(rec.static_mesh)} dynamic_tris={len(rec.dynamic_mesh)} "
        f"surfaces={len(rec.surfaces)} instances={len(rec.instances)}"
    )


if __name__ == "__main__":
    main()
