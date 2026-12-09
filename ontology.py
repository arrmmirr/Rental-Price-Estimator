import re
from typing import Dict, Any

# Municipal Real Estate Ontology Rules
ONTOLOGY_KEYWORDS = {
    "renovated": [r"\beuro\b", r"\brenovat", r"\bdesigner\b", r"\bnew repair\b", r"\bmodern\b"],
    "unrenovated": [r"\bcosmetic\b", r"\bold repair\b", r"\bneeds repair\b", r"\bunrenovat"],
    "monolith": [r"\bmonolith\b", r"\bnew building\b", r"\bnewly built\b"],
    "stone": [r"\bstone\b", r"\btufa\b", r"\bstalin\b"],
    "panel": [r"\bpanel\b", r"\bkhrushchev\b"],
}


def parse_property_description(description: str | None) -> Dict[str, Any]:
    """Extracts structured building and condition signals from free-text listing descriptions."""
    if not description:
        return {"detected_traits": [], "inferred_building_type": None, "inferred_renovated": None}

    text = description.lower()
    detected_traits = []
    inferred_building = None
    inferred_renovated = None

    for trait, patterns in ONTOLOGY_KEYWORDS.items():
        if any(re.search(p, text) for p in patterns):
            detected_traits.append(trait)
            if trait in ("monolith", "stone", "panel") and inferred_building is None:
                inferred_building = trait
            if trait == "renovated":
                inferred_renovated = 1
            elif trait == "unrenovated" and inferred_renovated is None:
                inferred_renovated = 0

    return {
        "detected_traits": detected_traits,
        "inferred_building_type": inferred_building,
        "inferred_renovated": inferred_renovated,
    }


def classify_municipal_tier(
    dist_city_center_km: float,
    dist_metro_km: float,
    dist_university_km: float,
) -> Dict[str, Any]:
    """Assigns a municipal baseline property value tier from proximity ontology rules."""
    if dist_city_center_km <= 1.5:
        return {
            "tier_code": "TIER_1_PRIME_CORE",
            "tier_label": "Tier 1 — Prime Municipal Core (Republic Sq. / Cascade Zone)",
            "baseline_index_multiplier": 1.25,
        }
    if dist_metro_km <= 1.2 or dist_university_km <= 1.5 or dist_city_center_km <= 3.5:
        return {
            "tier_code": "TIER_2_TRANSIT_ACADEMIC",
            "tier_label": "Tier 2 — Transit & University Proximity Belt",
            "baseline_index_multiplier": 1.05,
        }
    return {
        "tier_code": "TIER_3_OUTER_RESIDENTIAL",
        "tier_label": "Tier 3 — Outer Residential District",
        "baseline_index_multiplier": 0.85,
    }
