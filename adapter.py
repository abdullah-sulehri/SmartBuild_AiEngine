"""
adapter.py

Translation layer between SmartBuild's Prisma schema (real app data) and
the AI Engine's trained feature space (config.MATERIALS, TRUCK_TYPES,
CITY_DISTANCES_FROM_LAHORE_KM). Nothing here touches the database --
Next.js queries Prisma and sends raw field values over HTTP; this module
only maps those raw strings/numbers onto the vocabulary the models were
trained on.

Three mappings are needed because the schema and the training vocabulary
don't share a taxonomy:
1. Category.name (free text)      -> one of config.MATERIALS (fuzzy match)
2. RiderProfile.vehicleType (free text) -> one of config.TRUCK_TYPES (keyword match)
3. Order.deliveryCity / SupplierLocation.city -> distance_km (static lookup)

Supplier reliability (dispute_count, rating, on-time rate) is NOT mapped
here -- compute that in Next.js via Prisma (Dispute count per supplier,
Dispatch.deliveredAt vs promisedDeliveryDate) and send the resulting
numbers directly; the AI Engine has no way to know that without DB access.
"""

from __future__ import annotations

import difflib
import math
from typing import Literal

import config

# ---------------------------------------------------------------------------
# 1. Category name -> material
# ---------------------------------------------------------------------------
def map_category_to_material(category_name: str) -> str:
    """Match a free-text Category.name to a config.MATERIALS entry.

    Three tiers, most reliable first:
    1. Exact match (case-insensitive).
    2. Substring containment (case-insensitive) -- catches real-world
       names like "Portland Cement" or "GI Roofing Sheets" that a naive
       whole-string fuzzy ratio scores too low on due to length mismatch.
    3. difflib fuzzy ratio, for near-miss spelling/wording only.

    Raises ValueError (not a silent fallback) if nothing matches well
    enough -- a wrong material guess silently corrupts a cost prediction,
    so the caller (Next.js) should surface this as "please map this
    category to a material" rather than have it fail invisibly.
    """
    lowered = category_name.strip().lower()

    for material in config.MATERIALS:
        if material.lower() == lowered:
            return material

    for material in config.MATERIALS:
        m = material.lower()
        if m in lowered or lowered in m:
            return material

    matches = difflib.get_close_matches(category_name, config.MATERIALS, n=1, cutoff=0.6)
    if matches:
        return matches[0]

    raise ValueError(
        f"No material match for category '{category_name}'. "
        f"Known materials: {config.MATERIALS}"
    )


# ---------------------------------------------------------------------------
# 2. Vehicle type -> truck_type bucket
# ---------------------------------------------------------------------------
# Ordered by specificity -- checked top to bottom, first match wins.
_VEHICLE_KEYWORDS: list[tuple[str, Literal["mini", "6-wheeler", "10-wheeler"]]] = [
    ("10-wheel", "10-wheeler"),
    ("10 wheel", "10-wheeler"),
    ("trailer", "10-wheeler"),
    ("flatbed", "10-wheeler"),
    ("6-wheel", "6-wheeler"),
    ("6 wheel", "6-wheeler"),
    ("mazda", "6-wheeler"),
    ("mini", "mini"),
    ("pickup", "mini"),
    ("suzuki", "mini"),
    ("van", "mini"),
]
_DEFAULT_TRUCK_TYPE: Literal["mini", "6-wheeler", "10-wheeler"] = "6-wheeler"


def map_vehicle_to_truck_type(
    vehicle_type: str,
    material: str | None = None,
    quantity: float | None = None,
) -> Literal["mini", "6-wheeler", "10-wheeler"]:
    """Keyword-match RiderProfile.vehicleType (free text) to a truck_type bucket.

    When vehicle_type is empty or generic/unmatched and material + quantity
    are provided, infers the truck tier from the order quantity relative to
    config.QUANTITY_RANGE_BY_MATERIAL instead of blindly defaulting to 6-wheeler.
    """
    lowered = vehicle_type.lower().strip()
    if lowered:
        for keyword, truck_type in _VEHICLE_KEYWORDS:
            if keyword in lowered:
                return truck_type

    if material and quantity is not None and material in config.QUANTITY_RANGE_BY_MATERIAL:
        qty_min, qty_max = config.QUANTITY_RANGE_BY_MATERIAL[material]
        qty_frac = (quantity - qty_min) / max(qty_max - qty_min, 1e-9)
        if qty_frac < 0.33:
            return "mini"
        if qty_frac < 0.66:
            return "6-wheeler"
        return "10-wheeler"

    return _DEFAULT_TRUCK_TYPE


# ---------------------------------------------------------------------------
# 3. City -> distance_km
# ---------------------------------------------------------------------------
def _resolve_city_name(city_name: str) -> str | None:
    cleaned = city_name.strip().lower()
    if not cleaned:
        return None
    known_cities = list(config.CITY_DISTANCES_FROM_LAHORE_KM.keys())
    for city in known_cities:
        if city.lower() == cleaned:
            return city
    matches = difflib.get_close_matches(city_name.strip(), known_cities, n=1, cutoff=0.7)
    return matches[0] if matches else None


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def get_distance_km(city_name: str) -> float:
    """Look up distance_km for a delivery city from Lahore."""
    resolved = _resolve_city_name(city_name)
    if resolved:
        return config.CITY_DISTANCES_FROM_LAHORE_KM[resolved]

    known_cities = list(config.CITY_DISTANCES_FROM_LAHORE_KM.keys())
    raise ValueError(
        f"No distance mapping for city '{city_name}'. "
        f"Known cities: {known_cities}. Add it to "
        f"config.CITY_DISTANCES_FROM_LAHORE_KM."
    )


def get_city_distance_km(origin_city: str | None, destination_city: str) -> float:
    """Compute approximate road distance (km) between supplier origin_city and destination_city.

    Falls back to get_distance_km(destination_city) when origin_city is missing
    or unrecognized, while still validating destination_city strictly.
    """
    dest = _resolve_city_name(destination_city)
    if not dest:
        return get_distance_km(destination_city)

    if origin_city and origin_city.strip().lower() not in {"", "unknown"}:
        orig = _resolve_city_name(origin_city)
        if orig:
            if orig == dest:
                return 15.0
            if orig in config.CITY_COORDINATES and dest in config.CITY_COORDINATES:
                lat1, lon1 = config.CITY_COORDINATES[orig]
                lat2, lon2 = config.CITY_COORDINATES[dest]
                road_km = _haversine_km(lat1, lon1, lat2, lon2) * 1.25
                return round(max(road_km, 20.0), 1)

    return config.CITY_DISTANCES_FROM_LAHORE_KM[dest]