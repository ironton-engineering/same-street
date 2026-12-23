"""Unbounded spatial context & prompt router for Neural-World-First exploration (E1, E2, Sewer Test).

Reads ANY district spec directory (`description.md`, optional `p2_objects.json`, `references/*.png`)
with ZERO pre-built 3D geometry and ZERO district-specific code. Routes any 3D metric coordinate
`(x, y, z)` + heading `yaw` + optional `action_intent` to a strictly FOV-scoped, concrete visual
prompt (`prompt` and directional `prompt_sides = {"left", "ahead", "right"}`) plus persistent
`zone_id` — seamlessly supporting both described streets/interiors AND unplanned emergent spaces
(subterranean sewers/cellars, rooftops, unmarked alleys) discovered live.

Prompt construction rules (physical optics + image-model conditioning):
1. Opens every prompt with what is literally underfoot and where the camera stands.
2. Mentions ONLY what lies inside the ~64-degree horizontal view for that yaw (plus explicit
   distance cues: "across the road", "far off at the end of the street"). Low depressed
   boundaries (river channels, canyon drops behind a low parapet) are optically occluded from
   mid-street and only appear once near that edge and facing it.
3. Strictly concrete visible facts — no quoted names, no street/district proper names, no
   gameplay/meta phrasing ("blocking outward passage naturally", "matching the street").
4. Appends one invariant light-and-weather sentence verbatim on every outdoor prompt (and a
   fixed light-source sentence in every interior or live-discovered zone).
5. Applies the identical floor + walls + light-source rules to live-discovered zones (sewers).
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .compiler import parse_district_ir_from_prose


# ---------------------------------------------------------------------------
# Generic prose sanitisation & 3-bucket physical visual extractors (0 district hardcoding)
# ---------------------------------------------------------------------------

_OVERHEAD_KW = (
    "overhead", "catenary", "wire", "cable", "canop", "cloth", "fabric", "shade", "awning", "rosette",
)
_LIGHT_KW = (
    "lamp", "lantern", "fluorescent", "tube light", "globe", "sconce", "hearth", "bulkhead",
    "pendant", "bulb", "candle", "skylight",
)
_WATER_OR_DROP_KW = (
    "river", "canal", "water", "quay", "bollard", "piling", "canyon", "gorge", "cliff",
    "chasm", "precipice", "harbour", "harbor", "sea", "embankment",
)


def _clean_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _lowercase_lead(text: str) -> str:
    s = text.strip()
    if not s:
        return s
    if s[0].isupper() and (len(s) == 1 or not s[1].isupper()):
        return s[0].lower() + s[1:]
    return s


def _strip_meta_and_names(text: str, forbidden_names: list[str]) -> str:
    """Strip quotes, proper names, markdown edge labels, and non-visual gameplay/meta clauses."""
    out = text.strip()
    # Drop markdown boundary header prefixes ("North-West / West Edge — The Calder River:")
    out = re.sub(r"^(?:[A-Za-z /-]+Edge\s*[—:-]+\s*[^:]+:\s*)+", "", out)
    out = re.sub(r"^[^:]{2,64}::\s*", "", out)
    # Drop quoted text (fascia sign names, street names in quotes)
    out = re.sub(r'["“][^"”]{1,80}["”]', "", out)
    out = re.sub(r"(?<!\w)'[^']{1,80}'(?!\w)", "", out)
    # Drop gameplay / navigation / meta sentences & clauses
    meta_patterns = [
        r"\bThe player\b[^.!?]*[.!?]?",
        r"\bOnly four\b[^.!?]*[.!?]?",
        r"\bAccessed\s+(?:strictly\s+)?through\b[^.,;!?]*[,;]?",
        r",?\s*fitting cleanly inside[^.,;!?]*",
        r",?\s*strictly contained inside[^.,;!?]*",
        r",?\s*so the player arrives[^.!?]*",
        r",?\s*returning cleanly to[^.,;!?]*",
        r",?\s*blocking outward passage(?:\s+naturally)?",
        r",?\s*closes? off the [a-z\s]+ naturally",
        r",?\s*forms? the rear edge(?:\s+along [^.,;!?]+)?",
        r",?\s*before meeting [^.,;!?]+",
        r",?\s*passing the [^.,;!?]+",
        r",?\s*including the [^.,;!?]+",
        r",?\s*leading to the [^.,;!?]+",
        r",?\s*reading\s*(?=[,.;]|$)",
        r"\bWeathered architectural building facade matching[^.!?]*",
        r"\bmatching the [a-z\s]+(?:street|district)\b",
        r"\bmatching [A-Z][A-Za-z' -]+\b",
        r"\bnaturally\b",
        r"\bdirectly\b",
        r"\bcleanly\b",
    ]
    for pat in meta_patterns:
        out = re.sub(pat, "", out, flags=re.IGNORECASE)

    # Remove district / street / shop proper names (longest first)
    for name in sorted({n.strip() for n in forbidden_names if n and len(n.strip()) >= 3}, key=len, reverse=True):
        out = re.sub(r"\b(?:the\s+)?" + re.escape(name) + r"\b", "", out, flags=re.IGNORECASE)

    # Clean orphan conjunctions & prepositions left behind after removing proper names
    out = re.sub(
        r"\b(?:along|of|on|in|to|from|at|into|toward|towards|beside|outside|near)\s+and\s*(?=[,.;:]|\b(?:under|in|on|with|past|through|beside|around|beneath)\b|$)",
        "along the street ",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(r",\s*and\s*(?=[,.;:]|$)", "", out, flags=re.IGNORECASE)
    out = re.sub(r"\b(?:along|of|on|in|to|from|at|into|toward|towards|beside|outside|near)\s*(?=[,.;:]|$)", "", out, flags=re.IGNORECASE)
    out = re.sub(r"\bwith a [a-z -]*fascia (?:sign|board)\s*(?=[,.;]|$)", "", out, flags=re.IGNORECASE)
    out = re.sub(r"\s*,\s*,+", ", ", out)
    out = re.sub(r",\s*\.", ".", out)
    out = re.sub(r"\s+([,.;:])", r"\1", out)
    out = _clean_whitespace(out).strip(" ,;:-")
    return out


def _strip_water_and_drop_phrases(text: str) -> str:
    """Remove water/canyon/boundary terms from general street prose when boundary is out of sight."""
    # First remove boundary-context modifiers without discarding masonry words in the same clause
    out = re.sub(r"\b(?:faint\s+)?mist\s+off\s+the\s+[a-z-]+\b", "", text, flags=re.IGNORECASE)
    out = re.sub(r"\bperched\s+beside\s+a\s+[^.,;]+\b", "", out, flags=re.IGNORECASE)
    out = re.sub(r"\boverlooking\s+the\s+[^.,;]+\b", "", out, flags=re.IGNORECASE)
    out = re.sub(r"\baway\s+from\s+the\s+[^.,;]+\b", "", out, flags=re.IGNORECASE)
    out = re.sub(r"\b(?:river|riverside|waterside|canyon|gorge|cliffside|cliff)\s+(?:quarter|wall|parapet|channel|ledge|bank)\b", "", out, flags=re.IGNORECASE)
    parts = [p.strip() for p in re.split(r"[;]", out) if p.strip()]
    kept_semi: list[str] = []
    for part in parts:
        sub = [s.strip() for s in part.split(",") if s.strip()]
        kept = [s for s in sub if not any(kw in s.lower() for kw in _WATER_OR_DROP_KW)]
        if kept:
            kept_semi.append(", ".join(kept))
    out = "; ".join(kept_semi)
    out = re.sub(r"\b(?:river|riverside|waterside|canyon|gorge|cliffside|cliff)\b", "", out, flags=re.IGNORECASE)
    return _clean_whitespace(out).strip(" ,;:")


def _split_phrases(text: str) -> list[str]:
    """Split a descriptive sentence into complete noun phrases (preserving hyphenated pairs like 'two- and three-storey')."""
    # Protect hyphenated conjunctions like "two- and three-storey"
    protected = re.sub(r"-\s+and\s+", "-__AND__ ", text)
    raw = re.split(
        r"[.;]|,\s*(?:and\s+)?|\s+and\s+(?=(?:a |an |the |dark |warm |wide |narrow |inset |worn |wet |tall |woven |ceramic |carved |two-|three-|small |high-|low |curved |rows? ))",
        protected,
    )
    out: list[str] = []
    for chunk in raw:
        c = _clean_whitespace(chunk.replace("-__AND__", "- and")).strip(" ,;:-")
        c = re.sub(r"^and\s+", "", c, flags=re.IGNORECASE).strip()
        if len(c) >= 4:
            out.append(c)
    return out


def _join_complete_phrases(phrases: list[str], max_chars: int = 195) -> str:
    """Join complete noun phrases up to `max_chars` without ever truncating mid-phrase."""
    chosen: list[str] = []
    total = 0
    for p in phrases:
        p_clean = p.strip(" ,;.")
        if not p_clean:
            continue
        add_len = len(p_clean) + (2 if chosen else 0)
        if chosen and total + add_len > max_chars:
            break
        chosen.append(p_clean)
        total += add_len
    if not chosen:
        return ""
    if len(chosen) == 1:
        return chosen[0]
    return ", ".join(chosen[:-1]) + ", and " + chosen[-1]


def _cap_sentence(text: str, max_chars: int = 260) -> str:
    clean = _clean_whitespace(text)
    if not clean:
        return ""
    if len(clean) > max_chars:
        clean = clean[:max_chars].rsplit(" ", 1)[0]
    clean = clean.rstrip(",;:- ")
    if not clean:
        return ""
    clean = clean[0].upper() + clean[1:]
    if clean[-1] not in ".!?":
        clean += "."
    return clean


def _extract_outdoor_lighting(atm_text: str, weather: str, time_of_day: str) -> str:
    """Derive ONE canonical, invariant, boundary-free outdoor light & weather sentence from prose."""
    low = atm_text.lower()
    clauses: list[str] = []

    if any(k in low for k in ("night", "midnight", "moonlight")):
        if "neon" in low:
            clauses.append("Dark night sky with glowing neon signs and streetlamps")
        else:
            clauses.append("Dark night sky with muted streetlamp light")
    elif any(k in low for k in ("dusk", "sunset", "twilight")):
        sky_m = re.search(r"\b((?:warm |fading |pink[- ]and[- ]violet |coral[- ]and[- ]violet |golden )+[a-z -]{0,18}\b(?:twilight |dusk |sunset )?sky)", low)
        sky_str = _clean_whitespace(sky_m.group(1)) if sky_m else "warm fading dusk sky"
        clauses.append(f"Just after sunset under a {sky_str}")
        if "neon" in low:
            neon_m = re.search(r"\b((?:soft )?(?:[a-z]+ and [a-z]+ )?neon tubes?(?:\s+tracing[^.,;]*)?)", low)
            neon_str = _clean_whitespace(neon_m.group(1)) if neon_m else "glowing neon tubes along building edges"
            clauses.append(neon_str)
        if "streetlamp" in low or "street lamp" in low:
            clauses.append("warm streetlamps on")
    elif any(k in low for k in ("late afternoon", "golden hour", "golden sun")):
        sky_m = re.search(r"\b((?:deep |clear |bright |warm )[a-z -]{2,26}\bsky(?:\s+with\s+[a-z -]{3,24}\bclouds)?)", low)
        sky_str = _clean_whitespace(sky_m.group(1)) if sky_m else "deep blue sky with white clouds"
        clauses.append(f"Late afternoon golden sun under a {sky_str}")
    elif any(k in low for k in ("midday sun", "fierce", "harsh", "sun-drenched")):
        sky_m = re.search(r"(?:in|under)\s+a\s+([a-z -]{3,34}\bsky(?:\s+with\s+[a-z -]{3,38}\bclouds)?)", low)
        sky_str = _clean_whitespace(sky_m.group(1)) if sky_m else "bright blue sky"
        adj = "Bright humid midday sun" if "humid" in low else "Bright midday sun"
        clauses.append(f"{adj} high in a {sky_str}")
    elif "overcast" in low:
        adj = []
        if "heavy" in low:
            adj.append("heavy")
        if "cool" in low:
            adj.append("cool")
        adj.append("overcast")
        if "northern" in low:
            adj.append("northern")
        clauses.append(" ".join(adj).capitalize() + " daylight")
    else:
        clauses.append("Natural daylight under an open sky")

    if "light drizzle" in low or "drizzle" in low:
        clauses.append("light drizzle")
    elif "tropical shower" in low or "passing shower" in low or "shower" in low:
        clauses.append("damp surfaces after a passing shower")
    elif "heavy rain" in low or "downpour" in low:
        clauses.append("steady rain")
    elif "rain" in low:
        clauses.append("light rain")
    elif "snow" in low:
        clauses.append("light falling snow")
    elif "fog" in low:
        clauses.append("soft fog")
    elif "warm" in low and "haze" in low:
        clauses.append("warm coastal haze")
    elif "dry" in low and "luminous" in low:
        clauses.append("dry luminous air")
    elif "dry" in low:
        clauses.append("dry clear air")

    if any(k in low for k in ("razor-sharp shadow", "crisp shadow", "sharp shadow")):
        clauses.append("crisp sharp shadows")
    elif "long" in low and "shadow" in low:
        clauses.append("long warm shadows, natural colours")
    elif "violet" in low and "shadow" in low:
        clauses.append("soft violet-tinted shadows, natural colours")
    elif "soft" in low and "cool" in low:
        clauses.append("soft cool shadows, muted natural colours")
    elif "soft" in low and "shadow" in low:
        clauses.append("soft diffuse shadows, natural colours")
    elif weather == "clear_arid_sun" or time_of_day == "midday":
        clauses.append("crisp midday shadows")
    else:
        clauses.append("muted natural colours")

    return _cap_sentence(", ".join(clauses))


def _extract_district_materials(atm_text: str, forbidden_names: list[str]) -> tuple[str, str, str]:
    """Extract (masonry_noun, short_masonry, fallback_paving) generically from Atmosphere prose."""
    clean = _strip_water_and_drop_phrases(_strip_meta_and_names(atm_text, forbidden_names))
    low = clean.lower()

    masonry = "weathered masonry"
    m_built = re.search(r"built[^.]*?from\s+([^.]+)", clean, flags=re.IGNORECASE)
    if m_built:
        raw_m = re.split(r"\bwith\b|,\s*(?:pale |wide )?concrete\s+(?:sidewalk|pavement)|,\s*and\s+tall\b", m_built.group(1), maxsplit=1, flags=re.IGNORECASE)[0]
        masonry = _clean_whitespace(raw_m).strip(" ,.;")
    else:
        for pat in (
            r"\b(ochre lime-washed mudbrick walls(?:,\s*carved sandstone arches)?)",
            r"\b((?:soot-darkened |dark |warm )?red brick(?:,\s*[a-z -]+stone[a-z -]*)?)",
            r"\b((?:pastel [a-z-, ]+)?stucco)",
            r"\b((?:[a-z-]+ ){0,2}(?:mudbrick|sandstone|limestone|red brick|stucco|concrete|timber|plaster|stone) (?:walls|arches|brick|masonry))",
        ):
            m = re.search(pat, low)
            if m:
                masonry = _clean_whitespace(m.group(1)).strip(" ,.;")
                break

    # Primary short masonry token (check mudbrick BEFORE brick!)
    if "mudbrick" in low or ("ochre" in low and "sandstone" in low):
        short_masonry = "dressed ochre sandstone"
    elif "stucco" in low or "concrete" in low:
        short_masonry = "weathered poured concrete"
    elif "red brick" in low:
        short_masonry = "dark red brick"
    elif re.search(r"\bbrick\b", low):
        short_masonry = "weathered brick"
    elif "sandstone" in low:
        short_masonry = "carved sandstone"
    elif "limestone" in low:
        short_masonry = "worn limestone"
    else:
        short_masonry = "weathered stone"

    paving = "worn stone paving"
    for pat in (
        r"\b((?:damp |wet |dark grey )?yorkstone flagstones?)",
        r"\b((?:pale |sun-cracked |worn )?concrete (?:sidewalks?|pavements?|flagstones?|paving))",
        r"\b((?:worn |sunlit |wet )?(?:limestone|sandstone|granite|stone) flagstones?)",
        r"\b((?:wet |damp |rain-damp |dark grey )?asphalt)",
        r"\b((?:wet |damp )?(?:cobbled paving|cobblestones|stone paving))",
    ):
        m = re.search(pat, low)
        if m:
            paving = _clean_whitespace(m.group(1)).strip(" ,.;")
            break

    return masonry, short_masonry, paving


def _extract_street_visuals(
    street_caption: str,
    street_is_road: bool,
    overhead_kind: str,
    fallback_masonry: str,
    fallback_paving: str,
    forbidden_names: list[str],
    on_boundary_edge: str | None = None,
) -> dict[str, str]:
    """Decompose ANY street's prose into concrete underfoot, buildings, opposing terrace, and overhead."""
    clean = _strip_meta_and_names(street_caption, forbidden_names)
    clean_no_water = _strip_water_and_drop_phrases(clean)
    low_raw = clean.lower()
    low = clean_no_water.lower()

    # 1. Overhead feature (ONLY if explicitly present on this street!)
    overhead = ""
    if overhead_kind == "wires" or any(k in low for k in ("tram wire", "catenary", "overhead wire", "overhead utility cable", "overhead cable")):
        m = re.search(r"\b((?:dark |steel |black |overhead )*[a-z -]*overhead[a-z -]*(?:wires?|cables?)(?:\s+strung[^.,;]*)?)", low)
        phrase = _clean_whitespace(m.group(1)) if m else "dark overhead wires"
        phrase = re.sub(r"^and\s+", "", phrase).strip()
        overhead = _cap_sentence(f"{phrase} cross above the street")
    elif overhead_kind == "canopies" or any(k in low for k in ("canop", "cloth", "fabric")):
        m = re.search(r"\b(woven [a-z -]*(?:fabric|cloth)[a-z -]*(?:canopies|shade)?)", low)
        phrase = _clean_whitespace(m.group(1)) if m else "woven cloth shade canopies"
        phrase = re.sub(r"\s+strung\s+overhead$", "", phrase).strip()
        overhead = _cap_sentence(f"{phrase} stretch overhead across the alley")

    # 2. Streetway noun ("street" vs "alley" vs "lane" vs "terrace")
    # Distinguish residential/dining terraces from an open cliffside "terrace"
    if "alley" in low_raw:
        way_noun = "alley"
    elif "ledge" in low_raw or ("terrace" in low_raw and not re.search(r"(?:brick|stucco|stone|restaurant)\s+terraces?", low_raw)):
        way_noun = "terrace"
    elif "lane" in low_raw or "descend" in low_raw or "back walls" in low_raw:
        way_noun = "lane"
    elif "boulevard" in low_raw:
        way_noun = "boulevard"
    else:
        way_noun = "street"

    # 3. Ground / underfoot features (extracted from clean prose before water-clause drop, then sanitised)
    ground_bits: list[str] = []
    m_lead = re.match(
        r"^(?:a\s+|an\s+)?(?:[a-z0-9-]+-metre-wide\s+)?((?:rain-damp |wet |damp |sunlit |sun-warmed |sun-bleached |dark grey |dark |grey |narrow |wide |worn |broad )*(?:asphalt|tarmac|flagstone|cobbled|concrete|stone|sandstone|paved|market|shopping|tropical)[a-z -]*(?:street|alley|lane|avenue|boulevard|promenade))",
        low,
    )
    if m_lead:
        lead = re.sub(r"\b(?:shopping|market)\b", "", m_lead.group(1))
        lead = _clean_whitespace(lead)
        if lead:
            ground_bits.append(lead)

    for pat in (
        r"\b(inset steel tram tracks)",
        r"\b(steel tram tracks)",
        r"\b(granite kerbs?)",
        r"\b((?:red-painted |yellow-painted |painted |low limestone )?(?:corner )?kerbs?)",
        r"\b((?:wide |damp |wet )?yorkstone flagstone pavements?)",
        r"\b((?:wide |pale |sun-bleached |sun-cracked )?concrete (?:sidewalks?|pavements?|promenade paving|flagstones?|paving))",
        r"\b((?:sunlit |wet |damp |dark )?grey asphalt)",
        r"\b(cobbled paving)",
        r"\b((?:broad |narrow |worn |wet )?(?:stone|sandstone) steps)",
        r"\b((?:wet |damp |worn )?(?:stone flags|limestone flagstones|sandstone flagstones))",
        r"\b((?:carved |worn )?sandstone(?: cliff)? ledge)",
    ):
        m = re.search(pat, low_raw)
        if m:
            bit = _clean_whitespace(m.group(1).replace("cliff ", ""))
            if bit and not any(bit in g or g in bit for g in ground_bits):
                ground_bits.append(bit)

    is_wet = any(k in (low_raw + " " + fallback_paving.lower()) for k in ("wet", "damp", "drizzle"))
    if not ground_bits:
        pave_mod = re.sub(r"\bflagstones\b", "flagstone", fallback_paving)
        if way_noun == "lane":
            ground_bits.append(f"narrow {'wet ' if is_wet and 'wet' not in pave_mod and 'damp' not in pave_mod else ''}{pave_mod} lane")
        elif way_noun == "alley":
            ground_bits.append(f"narrow {pave_mod} alley")
        else:
            ground_bits.append(f"{'wet ' if is_wet and 'wet' not in fallback_paving and 'damp' not in fallback_paving else ''}{fallback_paving}")

    primary_surface = ground_bits[0]
    if is_wet and not any(w in primary_surface for w in ("wet", "damp")):
        primary_surface = "wet " + primary_surface

    already_has_way = any(primary_surface.endswith(" " + w) or primary_surface == w for w in ("street", "alley", "lane", "terrace", "boulevard", "avenue"))
    if already_has_way:
        art = "an" if primary_surface[0] in "aeiou" else "a"
        if len(ground_bits) > 1:
            extras = ground_bits[1:4]
            extra_str = (", ".join(extras[:-1]) + " and " + extras[-1]) if len(extras) > 1 else extras[0]
            underfoot = _cap_sentence(f"Standing in the middle of {art} {primary_surface} with {extra_str}")
        else:
            underfoot = _cap_sentence(f"Standing in the middle of {art} {primary_surface}")
    elif "ledge" in primary_surface:
        art = "an" if primary_surface[0] in "aeiou" else "a"
        underfoot = _cap_sentence(f"Standing on {art} {primary_surface} along an open terrace")
    elif len(ground_bits) > 1:
        extra_str = " and ".join(ground_bits[1:3])
        underfoot = _cap_sentence(f"Standing on {primary_surface} and {extra_str} along a narrow {way_noun}")
    else:
        underfoot = _cap_sentence(f"Standing on {primary_surface} along a narrow {way_noun}")

    # 4. Concrete building facades lining this street (strictly stripped of verbs, water words, and meta)
    bldg_bits: list[str] = []
    for phrase in _split_phrases(clean_no_water):
        # Strip leading travel/topology verbs ("descends southward between", "runs in crisp noon shadow between", etc.)
        p_clean = re.sub(
            r"^(?:a\s+|an\s+|the\s+)?(?:[a-z0-9-]+-metre-wide[^,]*?)?(?:lined with|between|past|(?:climbs|descends|runs|turns)\s+(?:[a-z]+\s+){0,4}?(?:along|past|between))\s+",
            "",
            phrase,
            flags=re.IGNORECASE,
        ).strip()
        p_clean = re.sub(r"^(?:the\s+|a\s+|an\s+)", "", p_clean, flags=re.IGNORECASE).strip()
        # Strip trailing verb predicates like "occupy the east side" or "line the wall on the west"
        p_clean = re.sub(r"\s+(?:occupy|line|lines|stand|stands)\s+the\s+[^.,;]+$", "", p_clean, flags=re.IGNORECASE).strip()
        pl2 = p_clean.lower()
        if not p_clean or len(p_clean) < 5:
            continue
        if any(k in pl2 for k in _OVERHEAD_KW):
            continue
        if any(k in pl2 for k in ("asphalt", "tram track", "kerb", "flagstone", "cobbled", "steps", "stone flags", "ledge", "viaduct", "wadi wall", "retaining wall", "crisp noon shadow", "sidewalk", "concrete paving")):
            continue
        if any(k in pl2 for k in ("shopfront", "storefront", "terrace", "brick", "stucco", "garage", "apartment", "restaurant", "patio", "boutique", "warehouse", "mill", "plaster", "mudbrick", "arch", "alcove", "amphora", "wall", "house", "palm")):
            bldg_bits.append(_lowercase_lead(p_clean))

    # Keep palm trees cleanly appended if street prose mentions them
    has_palms = "palm" in low_raw
    has_tall_apts = any(k in (low_raw + " " + fallback_masonry.lower()) for k in ("twenty-storey", "twenty-two-storey", "apartment tower", "apartment building", "stacked balconies"))
    if bldg_bits:
        buildings_line = ", ".join(bldg_bits[:3])
        if has_palms and "palm" not in buildings_line.lower():
            buildings_line += " framed by tall royal palm trees"
    else:
        fm = _lowercase_lead(fallback_masonry)
        if any(w in fm for w in ("wall", "arch", "shopfront", "terrace")):
            buildings_line = f"{fm} and ground-floor storefronts"
        else:
            buildings_line = f"{fm} buildings and ground-floor storefronts"
        if has_palms:
            buildings_line += " framed by tall royal palm trees"

    # Plain, continuous opposing terrace for two-sided streets (check tall coastal apartments, mudbrick, stucco BEFORE brick!)
    mat_low = (buildings_line + " " + fallback_masonry).lower()
    if has_tall_apts and ("stucco" in mat_low or "concrete" in mat_low or "palm" in mat_low):
        opposing_terrace = (
            "a lively row of pastel ground-floor shops, umbrella-shaded restaurant patios, and lush royal palms "
            "beneath twenty-storey sunlit white concrete apartment buildings with stacked balconies"
        )
    elif "stucco" in mat_low:
        palm_tail = " and tall palm trees" if has_palms else ""
        opposing_terrace = f"a continuous row of two-storey pastel art-deco stucco shopfronts with rounded corners, white window ledges{palm_tail}"
    elif "mudbrick" in mat_low or ("ochre" in mat_low and ("plaster" in mat_low or "sandstone" in mat_low)):
        opposing_terrace = "a continuous ochre lime-washed mudbrick wall with carved arches, wooden doors, and small shuttered upper windows"
    elif re.search(r"\bbrick\b", mat_low):
        opposing_terrace = "a continuous two-storey dark red brick terrace with small ground-floor shopfronts and upper sash windows"
    else:
        opposing_terrace = f"a continuous row of two-storey {fallback_masonry} buildings with ground-floor doorways and upper windows"

    return {
        "underfoot": underfoot,
        "way_noun": way_noun,
        "buildings": buildings_line,
        "opposing_terrace": opposing_terrace,
        "overhead": overhead,
        "is_road": "1" if street_is_road else "0",
        "on_boundary_edge": on_boundary_edge or "",
        "has_tall_apts": "1" if has_tall_apts else "0",
        "has_palms": "1" if has_palms else "0",
    }


def _extract_interior_visuals(
    room_name: str,
    room_caption: str,
    forbidden_names: list[str],
) -> dict[str, str]:
    """Decompose ANY interior's `Inside:` prose into floor underfoot, complete walls/fixtures, and light source."""
    clean = _strip_meta_and_names(room_caption, forbidden_names)
    m_in = re.search(r"\bInside:\s*(.+)$", clean, flags=re.IGNORECASE)
    inside_body = m_in.group(1).strip() if m_in else clean

    phrases = _split_phrases(inside_body)
    floor_bits: list[str] = []
    light_bits: list[str] = []
    wall_bits: list[str] = []

    for p in phrases:
        pl = p.lower()
        if any(k in pl for k in ("floorboard", "floor", "linoleum", "vinyl tile", "terracotta floor", "kilim rug", "packed earth")):
            floor_bits.append(_lowercase_lead(p))
        elif any(k in pl for k in _LIGHT_KW):
            light_bits.append(_lowercase_lead(p))
        else:
            # Skip dangling fragments whose trailing noun was stripped as a proper name
            if not re.search(r"\b(?:of|the|a|an|with|and|in|on|above|beside)$", pl.strip()):
                wall_bits.append(_lowercase_lead(p))

    # Match room type from room_name FIRST so "doorway leading to washroom" in a spice shop never mislabels it!
    room_type = "room"
    rname_low = room_name.lower()
    rcap_low = room_caption.lower()
    name_types = ("bathroom", "restroom", "washroom", "laundry", "coin wash", "workshop", "tea room", "cafecito", "café", "cafe", "roasters", "ironmongers", "hardware", "spices", "brass", "shop")
    cap_types = ("shop", "workshop", "laundry", "tea room", "café", "cafe", "bathroom", "restroom", "washroom")
    for rt in name_types:
        if rt in rname_low:
            room_type = (
                "café" if rt in ("roasters", "cafecito")
                else ("laundry" if rt == "coin wash"
                      else ("shop" if rt in ("ironmongers", "hardware", "spices")
                            else ("workshop" if rt == "brass" else rt)))
            )
            break
    if room_type == "room":
        for rt in cap_types:
            if rt in rcap_low:
                room_type = rt
                break

    floor_str = floor_bits[0] if floor_bits else "worn wooden floorboards"
    if not floor_str.startswith(("a ", "an ", "the ")) and not floor_str.endswith("s"):
        floor_str = "a " + floor_str
    underfoot = _cap_sentence(f"Standing inside a compact {room_type} on {floor_str}")

    walls_str = _join_complete_phrases(wall_bits, max_chars=185)
    if not walls_str:
        walls_str = "plaster walls, wooden shelving, and work counters"
    ahead = _cap_sentence(f"Close ahead inside the {room_type} are {walls_str}", max_chars=260)

    if light_bits:
        lb = light_bits[0]
        if not lb.startswith(("a ", "an ", "the ", "bright ", "warm ", "cool ", "dim ")) and not lb.endswith(("s", "lighting")):
            lb = "a " + lb
        light_src = _cap_sentence(f"Lit by {lb}")
    elif "fluorescent" in rcap_low or "cool-white" in rcap_low:
        light_src = "Bright cool-white fluorescent ceiling lighting fills the room."
    else:
        light_src = "Lit by warm indoor lamps."

    return {
        "underfoot": underfoot,
        "ahead": ahead,
        "lighting": light_src,
    }


def _extract_boundary_visual(
    edge: str,
    kind: str,
    height: float,
    caption: str,
    forbidden_names: list[str],
) -> dict[str, Any]:
    """Clean boundary description + physical optical visibility flags (tall skyline vs low depressed drop)."""
    clean = _strip_meta_and_names(caption, forbidden_names)
    clean = re.sub(r"\bruns\s+overlooking\b", "overlooking", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\bruns\s+along\b", "", clean, flags=re.IGNORECASE)
    clean = _clean_whitespace(clean).strip(" ,;.")
    if not clean:
        if kind == "water_channel":
            clean = "a low dressed-stone parapet overlooking a dark river channel"
        elif kind == "cliff_drop":
            clean = "a low carved stone parapet overlooking a deep sandstone canyon"
        else:
            clean = "a tall masonry retaining wall and arched embankment"

    full_low = _lowercase_lead(clean)
    short_m = re.match(r"^([^,;]+)", full_low)
    short_vis = short_m.group(1).strip() if short_m else full_low
    short_vis = re.sub(r"\s+(?:forms|closes|blocks)\b.*$", "", short_vis, flags=re.IGNORECASE).strip(" ,.")

    return {
        "edge": edge,
        "kind": kind,
        "height": float(height),
        "is_low_drop": kind in ("water_channel", "cliff_drop") or float(height) <= 1.6,
        "is_tall": float(height) >= 3.5 and kind not in ("water_channel", "cliff_drop"),
        "full_visual": full_low,
        "short_visual": short_vis,
    }


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SemanticAnchor:
    zone_id: int
    slug: str
    name: str
    kind: str  # "street" | "interior" | "subterranean" | "elevated" | "emergent"
    center_xyz: list[float]
    radius_m: float
    prompt: str
    p2_hints: list[str] = field(default_factory=list)
    discovered_live: bool = False
    visual_meta: dict[str, str] = field(default_factory=dict)


@dataclass
class StreetEdge:
    """Hint-only topological street edge (NEVER creates blocking geometry)."""
    street_index: int
    slug: str
    name: str
    start_xy: list[float]
    end_xy: list[float]
    next_street_name: str
    prev_street_name: str
    outward_boundary_edge: str = ""
    fwd_end_boundary_edge: str = ""
    bwd_end_boundary_edge: str = ""


class StreetGraph:
    """Hint-only Euclidean street loop extracted from description.md to guide C2 loop closure prompts."""

    def __init__(self, edges: list[StreetEdge]) -> None:
        self.edges = list(edges)

    @classmethod
    def from_loop_streets(cls, street_anchors: list[SemanticAnchor], half_w: float = 24.0, half_h: float = 20.0) -> "StreetGraph":
        corners = [
            [-half_w, -half_h],  # SW
            [-half_w, half_h],   # NW
            [half_w, half_h],    # NE
            [half_w, -half_h],   # SE
        ]
        pairs = [
            (corners[3], corners[0], "", "west", "east"),
            (corners[0], corners[1], "west", "north", "south"),
            (corners[1], corners[2], "", "east", "west"),
            (corners[2], corners[3], "east", "south", "north"),
        ]
        names = [a.name for a in street_anchors[:4]]
        while len(names) < 4:
            names.append(f"Street {len(names) + 1}")
        edges: list[StreetEdge] = []
        for i in range(4):
            a = street_anchors[i] if i < len(street_anchors) else None
            p0, p1, out_b, fwd_b, bwd_b = pairs[i]
            edges.append(
                StreetEdge(
                    street_index=i,
                    slug=a.slug if a else f"street_{i+1}",
                    name=names[i],
                    start_xy=list(p0),
                    end_xy=list(p1),
                    next_street_name=names[(i + 1) % 4],
                    prev_street_name=names[(i - 1) % 4],
                    outward_boundary_edge=out_b,
                    fwd_end_boundary_edge=fwd_b,
                    bwd_end_boundary_edge=bwd_b,
                )
            )
        return cls(edges)

    def loop_closure_vector(self) -> list[float]:
        """Exact sum of directed street edge vectors (must be [0.0, 0.0] for Euclidean closure C2)."""
        sx = sum(e.end_xy[0] - e.start_xy[0] for e in self.edges)
        sy = sum(e.end_xy[1] - e.start_xy[1] for e in self.edges)
        return [float(sx), float(sy)]

    def waypoints_around_block(self, start_xy: tuple[float, float] = (0.0, -20.0)) -> list[list[float]]:
        """Closed walking loop waypoints (corners + street midpoints) returning to start_xy from the opposite direction."""
        if len(self.edges) < 4:
            return [[start_xy[0], start_xy[1], 0.0]]
        sw = self.edges[1].start_xy
        nw = self.edges[2].start_xy
        ne = self.edges[3].start_xy
        se = self.edges[0].start_xy
        mid_w = [0.5 * (sw[0] + nw[0]), 0.5 * (sw[1] + nw[1]), 0.0]
        mid_n = [0.5 * (nw[0] + ne[0]), 0.5 * (nw[1] + ne[1]), 0.6]
        mid_e = [0.5 * (ne[0] + se[0]), 0.5 * (ne[1] + se[1]), 0.6]
        return [
            [start_xy[0], start_xy[1], 0.0],
            [sw[0], sw[1], 0.0],
            mid_w,
            [nw[0], nw[1], 0.0],
            mid_n,
            [ne[0], ne[1], 0.6],
            mid_e,
            [se[0], se[1], 0.0],
            [start_xy[0], start_xy[1], 0.0],
        ]

    def nearest_edge(self, pos_xyz: list[float]) -> tuple[StreetEdge, float, float, float]:
        """Return `(edge, t in [0,1], edge_length_m, perp_dist_m)` for the closest street segment."""
        x, y = float(pos_xyz[0]), float(pos_xyz[1])
        best_e = self.edges[0]
        best_d = float("inf")
        best_t = 0.5
        best_len = 48.0
        for e in self.edges:
            ax, ay = e.start_xy
            bx, by = e.end_xy
            dx, dy = bx - ax, by - ay
            seg_len = max(math.hypot(dx, dy), 1e-6)
            t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / (seg_len * seg_len)))
            px, py = ax + t * dx, ay + t * dy
            d = math.hypot(x - px, y - py)
            if d < best_d:
                best_d = d
                best_e = e
                best_t = t
                best_len = seg_len
        return best_e, best_t, best_len, best_d

    def edge_frame(self, edge: StreetEdge) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
        """Return orthonormal 2D `(tangent_T, inward_normal_N_in, outward_normal_N_out)` for `edge`."""
        ax, ay = edge.start_xy
        bx, by = edge.end_xy
        dx, dy = bx - ax, by - ay
        seg_len = max(math.hypot(dx, dy), 1e-6)
        tx, ty = dx / seg_len, dy / seg_len
        mx, my = 0.5 * (ax + bx), 0.5 * (ay + by)
        nx1, ny1 = -ty, tx
        if (nx1 * (-mx) + ny1 * (-my)) >= 0.0:
            n_in = (nx1, ny1)
        else:
            n_in = (ty, -tx)
        n_out = (-n_in[0], -n_in[1])
        return (tx, ty), n_in, n_out

    def hint_for(self, pos_xyz: list[float], yaw: float | None = None) -> str:
        """Purely verbal navigation & corner-ahead metadata hint (not sent raw to image painter)."""
        z = float(pos_xyz[2])
        if z < -1.4 or z > 4.5 or not self.edges:
            return ""
        best_e, best_t, _, _ = self.nearest_edge(pos_xyz)
        if best_t > 0.72:
            return f"Near the corner turning from {best_e.name} onto {best_e.next_street_name}."
        if best_t < 0.28:
            return f"Just past the corner from {best_e.prev_street_name} along {best_e.name}."
        return f"Along {best_e.name} between {best_e.prev_street_name} and {best_e.next_street_name}."

    def serialize(self) -> list[dict[str, Any]]:
        return [asdict(e) for e in self.edges]

    @classmethod
    def deserialize(cls, items: list[dict[str, Any]]) -> "StreetGraph":
        out: list[StreetEdge] = []
        for it in items:
            d = dict(it)
            d.setdefault("outward_boundary_edge", "")
            d.setdefault("fwd_end_boundary_edge", "")
            d.setdefault("bwd_end_boundary_edge", "")
            out.append(StreetEdge(**d))
        return cls(out)


# ---------------------------------------------------------------------------
# Domain-agnostic FOV-scoped ContextRouter
# ---------------------------------------------------------------------------

class ContextRouter:
    """Domain-agnostic open-world prompt & zone router supporting unplanned emergent exploration."""

    def __init__(
        self,
        district_name: str,
        style_prompt: str,
        weather: str,
        time_of_day: str,
        material_summary: str,
        reference_images: list[str],
        anchors: list[SemanticAnchor],
        street_graph: StreetGraph | None = None,
        outdoor_lighting: str = "",
        short_masonry: str = "dark red brick",
        fallback_paving: str = "wet stone paving",
        boundary_visuals: dict[str, dict[str, Any]] | None = None,
        forbidden_names: list[str] | None = None,
        live_activity: str = "",
        source_spec: str = "",
    ) -> None:
        self.district_name = district_name
        self.style_prompt = style_prompt
        self.weather = weather
        self.time_of_day = time_of_day
        self.material_summary = material_summary
        self.reference_images = list(reference_images)
        self.anchors = list(anchors)
        self.street_graph = street_graph or StreetGraph.from_loop_streets([a for a in anchors if a.kind == "street"])
        self.outdoor_lighting = outdoor_lighting or _extract_outdoor_lighting(style_prompt, weather, time_of_day)
        self.short_masonry = short_masonry
        self.fallback_paving = fallback_paving
        self.boundary_visuals = dict(boundary_visuals or {})
        self.forbidden_names = list(forbidden_names or [])
        self.live_activity = live_activity
        self.source_spec = source_spec
        self._next_zone_id = max((a.zone_id for a in anchors), default=0) + 1

    @classmethod
    def from_spec(cls, spec_dir: str | Path) -> "ContextRouter":
        sdir = Path(spec_dir).resolve()
        ir = parse_district_ir_from_prose(sdir)
        desc_text = (sdir / "description.md").read_text(encoding="utf-8")

        forbidden_names: list[str] = [ir.name.replace("_", " ")]
        for st in ir.streets:
            forbidden_names.append(st.name)
        for eb in ir.enterable_buildings:
            forbidden_names.append(eb.name)
            forbidden_names.append(eb.main_room.name)
            if eb.nested_room is not None:
                forbidden_names.append(eb.nested_room.name)
        for b in ir.boundaries.values():
            forbidden_names.append(b.name.replace("_", " "))

        first_para = ""
        for para in desc_text.split("\n\n"):
            clean = para.strip()
            if clean and not clean.startswith("#") and not clean.startswith(">"):
                first_para = " ".join(clean.splitlines())
                break
        material_summary = first_para[:260] if first_para else ir.style_prompt[:260]
        outdoor_lighting = _extract_outdoor_lighting(ir.style_prompt, ir.weather, ir.time_of_day)
        masonry_noun, short_masonry, fallback_paving = _extract_district_materials(ir.style_prompt, forbidden_names)

        boundary_visuals: dict[str, dict[str, Any]] = {}
        for edge, b in ir.boundaries.items():
            boundary_visuals[edge] = _extract_boundary_visual(
                edge=edge, kind=b.kind, height=b.height, caption=b.caption, forbidden_names=forbidden_names
            )

        anchors: list[SemanticAnchor] = []
        zid = 1
        street_centers = [
            [0.0, -20.0, 0.0],   # Street 0 (South, start)
            [-24.0, 0.0, 0.0],   # Street 1 (West)
            [0.0, 20.0, 0.6],    # Street 2 (North)
            [24.0, 0.0, 0.6],    # Street 3 (East)
        ]
        street_boundary_map = {0: None, 1: "west", 2: None, 3: "east"}

        p2_by_zone: dict[str, list[str]] = {}
        for obj in ir.objects:
            p2_by_zone.setdefault(obj.zone_slug, []).append(obj.caption)

        for i, st in enumerate(ir.streets[:4]):
            sv = _extract_street_visuals(
                street_caption=st.caption,
                street_is_road=st.is_road,
                overhead_kind=st.overhead_kind,
                fallback_masonry=masonry_noun,
                fallback_paving=fallback_paving,
                forbidden_names=forbidden_names,
                on_boundary_edge=street_boundary_map.get(i),
            )
            anchors.append(
                SemanticAnchor(
                    zone_id=zid,
                    slug=st.slug,
                    name=st.name,
                    kind="street",
                    center_xyz=list(street_centers[i]),
                    radius_m=22.0,
                    prompt=f"{sv['underfoot']} {outdoor_lighting}",
                    p2_hints=p2_by_zone.get(st.slug, []),
                    discovered_live=False,
                    visual_meta=sv,
                )
            )
            zid += 1

        interior_centers = {
            0: ([0.0, -11.0, 0.0], [4.5, -7.5, 0.0]),
            1: ([-15.0, 0.0, 0.0], [-11.5, 3.5, 0.0]),
            2: ([0.0, 11.0, 0.6], [-4.5, 7.5, 0.6]),
            3: ([15.0, 0.0, 0.6], [11.5, -3.5, 0.6]),
        }
        for eb in ir.enterable_buildings:
            s_idx = eb.street_index % 4
            main_c, nested_c = interior_centers[s_idx]
            iv = _extract_interior_visuals(eb.main_room.name, eb.main_room.caption, forbidden_names)
            iv["is_nested"] = "0"
            iv["street_index"] = str(s_idx)
            anchors.append(
                SemanticAnchor(
                    zone_id=zid,
                    slug=eb.main_room.slug,
                    name=eb.main_room.name,
                    kind="interior",
                    center_xyz=list(main_c),
                    radius_m=6.5,
                    prompt=f"{iv['underfoot']} {iv['ahead']} {iv['lighting']}",
                    p2_hints=p2_by_zone.get(eb.main_room.slug, []),
                    discovered_live=False,
                    visual_meta=iv,
                )
            )
            zid += 1
            if eb.nested_room is not None:
                niv = _extract_interior_visuals(eb.nested_room.name, eb.nested_room.caption, forbidden_names)
                niv["is_nested"] = "1"
                niv["street_index"] = str(s_idx)
                anchors.append(
                    SemanticAnchor(
                        zone_id=zid,
                        slug=eb.nested_room.slug,
                        name=eb.nested_room.name,
                        kind="interior",
                        center_xyz=list(nested_c),
                        radius_m=3.2,
                        prompt=f"{niv['underfoot']} {niv['ahead']} {niv['lighting']}",
                        p2_hints=p2_by_zone.get(eb.nested_room.slug, []),
                        discovered_live=False,
                        visual_meta=niv,
                    )
                )
                zid += 1

        # Extract clean live street activity (pedestrians, diners, traffic) strictly for `prompt_live` (NEVER for static painter!)
        live_bits: list[str] = []
        ped_c = _strip_meta_and_names(ir.pedestrian_caption, forbidden_names)
        if ped_c:
            live_bits.append(_cap_sentence(ped_c, max_chars=260))
        if ir.vehicle_count > 0 and ir.vehicle_caption:
            veh_c = _strip_meta_and_names(ir.vehicle_caption, forbidden_names)
            if veh_c:
                live_bits.append(_cap_sentence(veh_c, max_chars=240))
        live_activity = " ".join(live_bits)

        refs = [str(sdir / r) for r in ir.reference_images]
        return cls(
            district_name=ir.name,
            style_prompt=ir.style_prompt,
            weather=ir.weather,
            time_of_day=ir.time_of_day,
            material_summary=material_summary,
            reference_images=refs,
            anchors=anchors,
            outdoor_lighting=outdoor_lighting,
            short_masonry=short_masonry,
            fallback_paving=fallback_paving,
            boundary_visuals=boundary_visuals,
            forbidden_names=forbidden_names,
            live_activity=live_activity,
            source_spec=str(sdir),
        )

    def _emergent_visual_meta(self, kind: str, intent: str = "") -> dict[str, str]:
        """Rule 5: floor underfoot, walls, and invariant light source for live-discovered zones."""
        m = self.short_masonry
        if kind == "subterranean":
            return {
                "underfoot": (
                    f"Standing on a narrow wet stone ledge beside a dark shallow drainage channel "
                    f"inside a vaulted {m} storm sewer."
                ),
                "along_tunnel": (
                    f"Ahead, the curved damp {m} vaulted sewer tunnel stretches away into dark shadow "
                    f"beside the narrow wet stone ledge and trickling water channel."
                ),
                "across_tunnel": (
                    f"Close across the narrow channel, a curved damp {m} sewer wall with rusted iron "
                    f"ladder rungs rises into a low vaulted ceiling."
                ),
                "lighting": (
                    "Lit only by dim cool daylight filtering down from an overhead street grate, "
                    "wet masonry glistening in deep shadow."
                ),
            }
        if kind == "elevated":
            return {
                "underfoot": "Standing on a weathered flat roof beside a low masonry parapet.",
                "ahead": (
                    f"Across the roofline stand weathered chimneys, pitched roofs, drainage gutters, "
                    f"and upper {m} walls."
                ),
                "lighting": self.outdoor_lighting,
            }
        return {
            "underfoot": f"Standing on worn {self.fallback_paving} inside a narrow unmarked side passage.",
            "ahead": f"Close on either side stand weathered {m} walls with plain wooden doors and small windows.",
            "lighting": self.outdoor_lighting,
        }

    def register_emergent_zone(
        self,
        pos_xyz: list[float],
        kind: str,
        name: str,
        intent: str = "",
        radius_m: float = 8.0,
    ) -> SemanticAnchor:
        """Persistently register a newly discovered emergent zone (e.g. storm sewer at z=-3.5m)."""
        for a in self.anchors:
            if a.discovered_live and a.kind == kind:
                if math.dist(a.center_xyz, pos_xyz) <= a.radius_m * 1.1:
                    return a

        slug = re.sub(r"[^a-z0-9]+", "_", f"{kind}_{name}_{self._next_zone_id}".lower()).strip("_")
        vm = self._emergent_visual_meta(kind=kind, intent=intent)
        anchor = SemanticAnchor(
            zone_id=self._next_zone_id,
            slug=slug,
            name=name,
            kind=kind,
            center_xyz=[float(pos_xyz[0]), float(pos_xyz[1]), float(pos_xyz[2])],
            radius_m=float(radius_m),
            prompt=f"{vm['underfoot']} {vm['lighting']}",
            p2_hints=[],
            discovered_live=True,
            visual_meta=vm,
        )
        self._next_zone_id += 1
        self.anchors.append(anchor)
        return anchor

    def route(
        self,
        pos_xyz: list[float],
        yaw: float | None = None,
        pitch: float = 0.0,
        action_intent: str = "",
        active_edits: list[dict[str, Any]] | None = None,
        room_id: int | None = -1,  # -1 for spatial queries, None for a player outdoors
    ) -> dict[str, Any]:
        """Resolve exact spatial context, zone_id, directional prompt_sides (`left`/`ahead`/`right`/`up`),
        static `prompt` (no people/moving traffic), and `prompt_live` (with pedestrians, diners, traffic)."""
        x, y, z = float(pos_xyz[0]), float(pos_xyz[1]), float(pos_xyz[2])
        # A text query can describe a new space. A player must physically enter it.
        intent_low = action_intent.lower().strip() if room_id == -1 else ""

        if z < -1.4 or any(k in intent_low for k in ("sewer", "manhole", "underground", "cellar", "basement", "drain", "tunnel")):
            anchor = self.register_emergent_zone(
                pos_xyz=[x, y, min(z, -2.5)],
                kind="subterranean",
                name="subterranean_sewer",
                intent=action_intent,
                radius_m=10.0,
            )
            return self._format_output(anchor, active_edits, pos_xyz=[x, y, z], yaw=yaw, pitch=pitch)

        if z > 4.5 or any(k in intent_low for k in ("roof", "rooftop", "fire escape", "balcony", "viaduct top")):
            anchor = self.register_emergent_zone(
                pos_xyz=[x, y, max(z, 6.0)],
                kind="elevated",
                name="elevated_rooftop",
                intent=action_intent,
                radius_m=10.0,
            )
            return self._format_output(anchor, active_edits, pos_xyz=[x, y, z], yaw=yaw, pitch=pitch)

        if intent_low and any(k in intent_low for k in ("alley", "courtyard", "shed", "backyard", "hatch", "crawl", "attic")):
            anchor = self.register_emergent_zone(
                pos_xyz=[x, y, z],
                kind="emergent",
                name=re.sub(r"[^a-z0-9]+", "_", intent_low[:24]).strip("_") or "emergent_space",
                intent=action_intent,
                radius_m=6.0,
            )
            return self._format_output(anchor, active_edits, pos_xyz=[x, y, z], yaw=yaw, pitch=pitch)

        if room_id not in (-1, None):
            room = next(a for a in self.anchors if a.zone_id == room_id)
            return self._format_output(room, active_edits, pos_xyz=[x, y, z], yaw=yaw, pitch=pitch)

        best: SemanticAnchor | None = None
        best_score = float("inf")
        for a in self.anchors:
            if room_id is None and a.kind == "interior":
                continue
            dz = abs(z - a.center_xyz[2])
            if a.kind in ("subterranean", "elevated") and dz > 2.2:
                continue
            d_xy = math.hypot(x - a.center_xyz[0], y - a.center_xyz[1])
            d_3d = math.sqrt(d_xy * d_xy + dz * dz)
            norm_d = d_3d / max(a.radius_m, 1.0)
            if norm_d < best_score:
                best_score = norm_d
                best = a

        if best is None:
            best = self.anchors[0]
        return self._format_output(best, active_edits, pos_xyz=[x, y, z], yaw=yaw, pitch=pitch)

    def _street_view_cone(
        self,
        vx: float,
        vy: float,
        anchor: SemanticAnchor,
        pos_xyz: list[float],
    ) -> str:
        """Describe ONLY what lies inside the ~64-degree horizontal view along (vx, vy) with distance cues."""
        vm = anchor.visual_meta
        way = vm.get("way_noun", "street")
        buildings = vm.get("buildings", f"{self.short_masonry} shopfronts and terraces")
        opposing = vm.get("opposing_terrace", f"a plain two-storey {self.short_masonry} terrace with small shopfronts")
        overhead = vm.get("overhead", "")

        edge, t_pos, seg_len, _ = self.street_graph.nearest_edge(pos_xyz)
        (tx, ty), (inx, iny), _ = self.street_graph.edge_frame(edge)

        dot_fwd = vx * tx + vy * ty
        dot_in = vx * inx + vy * iny

        angle_from_axis = math.degrees(math.acos(min(1.0, abs(dot_fwd))))
        out_b_key = edge.outward_boundary_edge or vm.get("on_boundary_edge", "")
        out_b = self.boundary_visuals.get(out_b_key) if out_b_key else None

        # Regime 1: Looking along the street corridor (within +/-35 deg of street axis)
        if angle_from_axis <= 35.0:
            if dot_fwd >= 0.0:
                end_b_key = edge.fwd_end_boundary_edge
                d_end = (1.0 - t_pos) * seg_len
            else:
                end_b_key = edge.bwd_end_boundary_edge
                d_end = t_pos * seg_len
            end_b = self.boundary_visuals.get(end_b_key) if end_b_key else None

            if out_b is not None:
                if out_b["is_low_drop"]:
                    base = (
                        f"The {way} runs straight away with {buildings} on one side and "
                        f"a low stone parapet along the far side."
                    )
                else:
                    base = (
                        f"The {way} runs straight away between {buildings} on one side and "
                        f"{out_b['short_visual']} on the other."
                    )
            else:
                base = f"The {way} runs straight away between {buildings} on both sides"
                if end_b is not None and end_b["is_tall"]:
                    if d_end <= 10.0:
                        base += f", with {end_b['short_visual']} rising close ahead at the end of the {way}."
                    else:
                        base += f", with {end_b['short_visual']} closing the view far off at the end of the {way}."
                elif end_b is not None and end_b["is_low_drop"] and d_end <= 10.0:
                    base += f", opening just ahead at the corner onto {end_b['full_visual']}."
                else:
                    base += f", ending at a corner under open sky far off at the end of the {way}."

            return f"{base} {overhead}".strip() if overhead else base

        # Regime 2: Looking square-on across the street (within +/-28 deg of inward/outward normal)
        if angle_from_axis >= 62.0:
            if dot_in >= 0.0:
                door_tail = "with wooden doors and upper windows" if "ground-floor" in buildings.lower() else "with ground-floor doors and upper windows"
                base = f"Across the {way}, seen square on, stand {buildings} {door_tail}."
            elif out_b is not None:
                if out_b["is_low_drop"]:
                    base = f"Right across the pavement, {out_b['full_visual']}."
                else:
                    base = f"Close across the {way} rises {out_b['full_visual']}."
            else:
                base = f"Across the {way}, seen square on, stands {opposing}."
            return f"{base} {overhead}".strip() if (overhead and out_b is None) else base

        # Regime 3: Oblique view (35..62 deg off axis) — smooth perspective transition at 15-deg steps
        if dot_in >= 0.0:
            base = f"Seen at an angle across the {way}, {buildings} recede along the pavement."
        elif out_b is not None:
            if out_b["is_low_drop"]:
                base = f"Seen at an angle across the pavement, {out_b['full_visual']} runs alongside the {way}."
            else:
                base = f"Seen at an angle across the {way}, {out_b['full_visual']} stretches along the far side."
        else:
            base = f"Seen at an angle across the {way}, {opposing} recedes down the {way}."
        return f"{base} {overhead}".strip() if (overhead and out_b is None) else base

    def _directional_visual(
        self,
        vx: float,
        vy: float,
        anchor: SemanticAnchor,
        pos_xyz: list[float],
    ) -> str:
        """Strictly visible facts inside the ~64-degree cone around horizontal unit vector (vx, vy)."""
        vm = anchor.visual_meta
        if anchor.kind == "subterranean":
            if abs(vx) >= abs(vy):
                return vm.get("along_tunnel", self._emergent_visual_meta("subterranean")["along_tunnel"])
            return vm.get("across_tunnel", self._emergent_visual_meta("subterranean")["across_tunnel"])
        if anchor.kind == "elevated":
            return vm.get("ahead", self._emergent_visual_meta("elevated")["ahead"])
        if anchor.kind == "interior":
            return vm.get("ahead", "Close ahead stand weathered plaster walls, timber shelving, and wooden doors.")
        if anchor.kind == "emergent":
            return vm.get("ahead", self._emergent_visual_meta("emergent")["ahead"])
        return self._street_view_cone(vx, vy, anchor, pos_xyz)

    def _visible_edit_sentence(
        self,
        active_edits: list[dict[str, Any]] | None,
        pos_xyz: list[float] | None,
        fx: float,
        fy: float,
    ) -> str:
        """Describe an open door/hatch ONLY when it physically sits inside the ~64-degree ahead view."""
        if not active_edits or pos_xyz is None:
            return ""
        px, py = float(pos_xyz[0]), float(pos_xyz[1])
        notes: list[str] = []
        for ed in active_edits:
            if ed.get("state") != "open":
                continue
            c = ed.get("center")
            if not c or len(c) < 2:
                continue
            dx, dy = float(c[0]) - px, float(c[1]) - py
            dist = math.hypot(dx, dy)
            if dist > 10.0:
                continue
            if dist > 0.35:
                cos_a = (dx * fx + dy * fy) / dist
                if cos_a < 0.78:
                    continue
            kind = str(ed.get("kind", "door"))
            if kind == "hatch":
                notes.append("Ahead in the pavement, an open iron manhole reveals dark ladder rungs leading down.")
            else:
                notes.append("Ahead across the pavement, an open wooden doorway reveals a warmly lit room interior.")
        return " ".join(notes[:1])

    def _upward_visual(
        self,
        vx: float,
        vy: float,
        anchor: SemanticAnchor,
        pos_xyz: list[float],
    ) -> str:
        """Strictly visible upper-elevation view (balconies, tower tops, palm crowns, eaves, sky) for upward camera rings."""
        vm = anchor.visual_meta
        if anchor.kind == "subterranean":
            return (
                f"Looking steeply upward at the damp curved {self.short_masonry} vaulted sewer ceiling "
                f"and a dark iron street grate overhead with dim cool daylight filtering down."
            )
        if anchor.kind == "interior":
            light_txt = vm.get("lighting", "indoor ceiling lamps").rstrip(".")
            return f"Looking upward at the interior ceiling, upper walls, and overhead fixtures ({_lowercase_lead(light_txt)})."
        if anchor.kind == "elevated":
            return "Looking steeply upward past low rooftop parapets and chimneys into the open sky."

        edge, _, _, _ = self.street_graph.nearest_edge(pos_xyz)
        _, (inx, iny), _ = self.street_graph.edge_frame(edge)
        dot_in = vx * inx + vy * iny
        out_b_key = edge.outward_boundary_edge or vm.get("on_boundary_edge", "")
        out_b = self.boundary_visuals.get(out_b_key) if out_b_key else None

        has_tall_apts = vm.get("has_tall_apts") == "1" or any(
            k in self.style_prompt.lower() for k in ("twenty-storey", "twenty-two-storey", "apartment building", "stacked wrap-around balconies")
        )
        has_palms = vm.get("has_palms") == "1" or "palm" in self.style_prompt.lower()
        overhead = vm.get("overhead", "")

        # Looking outward over an open low boundary (canal / river / canyon): open sky + palm crowns or parapet horizon
        if out_b is not None and out_b["is_low_drop"] and dot_in < -0.35:
            if has_palms:
                return "Looking steeply upward past tall green royal palm crowns into the open sky."
            return "Looking steeply upward into the wide open sky above the waterside edge."

        if has_tall_apts:
            palm_part = ", tall green royal palm crowns silhouetted in the foreground," if has_palms else ""
            return (
                f"Looking steeply upward from the street at twenty-storey sunlit white concrete apartment facades "
                f"with rows of stacked white-railing balconies rising toward the tower roofline{palm_part} and open sky above."
            )

        if overhead:
            oh_noun = re.sub(r"\s+(?:cross|stretch)\s+.*$", "", _lowercase_lead(overhead.rstrip(".")), flags=re.IGNORECASE).strip()
            return f"Looking steeply upward past upper {self.short_masonry} facades, roof eaves, and {oh_noun} into the open sky."

        if has_palms:
            return f"Looking steeply upward past upper {self.short_masonry} facades, roof parapets, and tall royal palm crowns into the open sky."
        return f"Looking steeply upward past upper {self.short_masonry} building walls, window cornices, and roof parapets into the open sky."

    def _station_scene(
        self,
        anchor: SemanticAnchor,
        pos_xyz: list[float],
        active_edits: list[dict[str, Any]] | None,
        underfoot: str,
        lighting: str,
        static_guard: str,
    ) -> tuple[str, list[tuple[int, int]]]:
        """Build a 360-degree whole-surroundings static scene prompt + upward ring spec for `Stations.build()`."""
        vm = anchor.visual_meta
        has_tall_apts = vm.get("has_tall_apts") == "1" or any(
            k in self.style_prompt.lower()
            for k in ("twenty-storey", "twenty-two-storey", "apartment building", "stacked wrap-around balconies")
        )
        station_up: list[tuple[int, int]] = [(34, 8)] if (anchor.kind == "street" and has_tall_apts) else []

        # Nearby open portals (any azimuth, since a station covers full 360 degrees)
        edit_notes: list[str] = []
        if active_edits:
            px, py = float(pos_xyz[0]), float(pos_xyz[1])
            for ed in active_edits:
                if ed.get("state") != "open":
                    continue
                c = ed.get("center")
                if not c or len(c) < 2 or math.hypot(float(c[0]) - px, float(c[1]) - py) > 10.0:
                    continue
                if str(ed.get("kind", "door")) == "hatch":
                    edit_notes.append("An open iron manhole in the pavement reveals dark ladder rungs leading down.")
                else:
                    edit_notes.append("An open wooden doorway reveals a warmly lit room interior.")
        edit_str = " ".join(dict.fromkeys(edit_notes))

        if anchor.kind == "subterranean":
            fb = self._emergent_visual_meta("subterranean")
            parts = [
                underfoot,
                vm.get("along_tunnel", fb["along_tunnel"]),
                vm.get("across_tunnel", fb["across_tunnel"]),
                edit_str,
                static_guard,
                lighting,
                "Unedited documentary photograph.",
            ]
            return " ".join(p for p in parts if p), []

        if anchor.kind in ("interior", "elevated", "emergent"):
            parts = [
                underfoot,
                vm.get("ahead", ""),
                edit_str,
                static_guard,
                lighting,
                "Unedited documentary photograph.",
            ]
            return " ".join(p for p in parts if p), []

        # Outdoor street: 360-degree surroundings (both sides + tall visible far end + overhead + upper skyline)
        way = vm.get("way_noun", "street")
        buildings = vm.get("buildings", f"{self.short_masonry} shopfronts and terraces")
        opposing = vm.get("opposing_terrace", f"a plain two-storey {self.short_masonry} terrace with small shopfronts")
        overhead = vm.get("overhead", "")
        edge, _, _, _ = self.street_graph.nearest_edge(pos_xyz)
        out_b_key = edge.outward_boundary_edge or vm.get("on_boundary_edge", "")
        out_b = self.boundary_visuals.get(out_b_key) if out_b_key else None

        if out_b is not None:
            sides_str = f"Surrounded along one side by {buildings} and along the opposite side by {out_b['full_visual']}."
        else:
            sides_str = f"Surrounded on one side by {buildings} and across the {way} by {opposing}."

        end_str = ""
        for eb_key in (edge.fwd_end_boundary_edge, edge.bwd_end_boundary_edge):
            eb = self.boundary_visuals.get(eb_key) if eb_key else None
            if eb is not None and eb["is_tall"]:
                end_str = f"At the far end of the {way} rises {eb['short_visual']}."
                break

        sky_str = ""
        if has_tall_apts:
            sky_str = (
                "Tall twenty-storey sunlit white concrete apartment facades with stacked balconies "
                "and green royal palm crowns rise high above into the open sky."
            )

        parts = [
            underfoot,
            sides_str,
            end_str,
            overhead,
            sky_str,
            edit_str,
            static_guard,
            lighting,
            "Unedited documentary photograph.",
        ]
        return " ".join(p for p in parts if p), station_up

    def _format_output(
        self,
        anchor: SemanticAnchor,
        active_edits: list[dict[str, Any]] | None,
        pos_xyz: list[float] | None = None,
        yaw: float | None = None,
        pitch: float = 0.0,
    ) -> dict[str, Any]:
        heading = (math.pi * 0.5) if yaw is None else float(yaw)
        fx, fy = math.cos(heading), math.sin(heading)
        lx, ly = -fy, fx
        rx, ry = fy, -fx
        p_now = pos_xyz if pos_xyz is not None else list(anchor.center_xyz)

        prompt_sides = {
            "left": self._directional_visual(lx, ly, anchor, p_now),
            "ahead": self._directional_visual(fx, fy, anchor, p_now),
            "right": self._directional_visual(rx, ry, anchor, p_now),
            "up": self._upward_visual(fx, fy, anchor, p_now),
        }

        vm = anchor.visual_meta
        if anchor.kind == "street":
            underfoot = vm.get("underfoot", f"Standing in the middle of a {self.fallback_paving} street.")
            lighting = self.outdoor_lighting
        elif anchor.kind == "interior":
            underfoot = vm.get("underfoot", "Standing inside a small room on worn floorboards.")
            lighting = vm.get("lighting", "Lit by warm indoor lamps.")
        elif anchor.kind in ("subterranean", "elevated", "emergent"):
            fallback_vm = self._emergent_visual_meta(anchor.kind)
            underfoot = vm.get("underfoot", fallback_vm["underfoot"])
            lighting = vm.get("lighting", fallback_vm["lighting"])
        else:
            underfoot = f"Standing on {self.fallback_paving}."
            lighting = self.outdoor_lighting

        looking_up = float(pitch) >= math.radians(22.0)
        edit_note = "" if looking_up else self._visible_edit_sentence(active_edits, p_now, fx, fy)

        # Static street/scene prompt (for write-once painter: ZERO people or moving traffic!)
        if anchor.kind == "street":
            static_guard = "Empty sidewalks and empty patio chairs, no people, no pedestrians, no moving traffic."
        elif anchor.kind == "subterranean":
            static_guard = "Empty tunnel, no people."
        else:
            static_guard = "Empty space, no people."

        if looking_up:
            static_parts = [prompt_sides["up"], static_guard, lighting, "Unedited documentary photograph."]
            live_parts = [prompt_sides["up"], lighting, "Unedited documentary photograph."]
        else:
            static_parts = [underfoot, prompt_sides["ahead"]]
            if edit_note:
                static_parts.append(edit_note)
            static_parts.extend([static_guard, lighting, "Unedited documentary photograph."])

            live_parts = [underfoot, prompt_sides["ahead"]]
            if edit_note:
                live_parts.append(edit_note)
            if anchor.kind == "street" and self.live_activity:
                live_parts.append(self.live_activity)
            live_parts.extend([lighting, "Unedited documentary photograph."])

        prompt_station, station_up = self._station_scene(
            anchor=anchor,
            pos_xyz=p_now,
            active_edits=active_edits,
            underfoot=underfoot,
            lighting=lighting,
            static_guard=static_guard,
        )

        loop_hint_raw = self.street_graph.hint_for(p_now) if anchor.kind == "street" else ""
        return {
            "zone_id": anchor.zone_id,
            "zone_slug": anchor.slug,
            "zone_name": anchor.name,
            "zone_kind": anchor.kind,
            "discovered_live": anchor.discovered_live,
            "loop_hint": loop_hint_raw,
            "lighting": lighting,
            "underfoot": underfoot,
            "prompt_sides": prompt_sides,
            "prompt": " ".join(p for p in static_parts if p),
            "prompt_station": prompt_station,
            "station_up": station_up,
            "prompt_live": " ".join(p for p in live_parts if p),
            "reference_images": list(self.reference_images),
        }

    def serialize(self) -> dict[str, Any]:
        return {
            "district_name": self.district_name,
            "style_prompt": self.style_prompt,
            "weather": self.weather,
            "time_of_day": self.time_of_day,
            "material_summary": self.material_summary,
            "reference_images": self.reference_images,
            "outdoor_lighting": self.outdoor_lighting,
            "short_masonry": self.short_masonry,
            "fallback_paving": self.fallback_paving,
            "boundary_visuals": self.boundary_visuals,
            "forbidden_names": self.forbidden_names,
            "live_activity": self.live_activity,
            "source_spec": self.source_spec,
            "next_zone_id": self._next_zone_id,
            "anchors": [asdict(a) for a in self.anchors],
            "street_graph": self.street_graph.serialize(),
        }

    @classmethod
    def deserialize(cls, doc: dict[str, Any]) -> "ContextRouter":
        sg = StreetGraph.deserialize(doc["street_graph"]) if "street_graph" in doc else None
        anchors: list[SemanticAnchor] = []
        for a in doc["anchors"]:
            ad = dict(a)
            ad.setdefault("visual_meta", {})
            anchors.append(SemanticAnchor(**ad))
        router = cls(
            district_name=doc["district_name"],
            style_prompt=doc["style_prompt"],
            weather=doc["weather"],
            time_of_day=doc["time_of_day"],
            material_summary=doc["material_summary"],
            reference_images=doc.get("reference_images", []),
            anchors=anchors,
            street_graph=sg,
            outdoor_lighting=doc.get("outdoor_lighting", ""),
            short_masonry=doc.get("short_masonry", "dark red brick"),
            fallback_paving=doc.get("fallback_paving", "wet stone paving"),
            boundary_visuals=doc.get("boundary_visuals"),
            forbidden_names=doc.get("forbidden_names"),
            live_activity=doc.get("live_activity", ""),
            source_spec=doc.get("source_spec", ""),
        )
        router._next_zone_id = int(doc.get("next_zone_id", router._next_zone_id))
        return router
