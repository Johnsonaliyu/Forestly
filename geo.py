"""Small geography helpers with no numpy, so light jobs (like fire alerts) can use them."""
import math

import httpx

from common import log

# UNEP-WCMC's own WDPA service first, a public ArcGIS copy as backup.
# WDPA data is free for non-commercial use; commercial use needs UNEP-WCMC's permission.
WDPA_SERVICES = [
    "https://data-gis.unep-wcmc.org/server/rest/services/ProtectedSites/The_World_Database_of_Protected_Areas/FeatureServer",
    "https://services1.arcgis.com/RTK5Unh1Z71JKIiR/ArcGIS/rest/services/WDPA_WFL1/FeatureServer",
]
NEAR_PROTECTED_M = 3000     # report "near a protected area" within this distance
_layer_cache = {}


# ---------------- areas ----------------
def circle_bbox(lat, lng, radius_km):
    dlat = radius_km / 111.0
    dlng = radius_km / (111.0 * math.cos(math.radians(lat)))
    return [lng - dlng, lat - dlat, lng + dlng, lat + dlat]


def area_ring(area):
    """The user's drawn boundary as [(lng, lat), ...], or None for a pin-and-radius area."""
    poly = area.get("polygon")
    if not poly:
        return None
    if isinstance(poly[0][0], (list, tuple)):   # tolerate a nested GeoJSON-style ring
        poly = poly[0]
    return [(float(p[0]), float(p[1])) for p in poly]


def area_bbox(area):
    """[west, south, east, north] of the area; polygon areas use the polygon's own extent."""
    ring = area_ring(area)
    if ring:
        xs, ys = [p[0] for p in ring], [p[1] for p in ring]
        pad = 0.0005
        return [min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad]
    return circle_bbox(area["lat"], area["lng"], area["radius_km"])


def point_in_ring(x, y, ring):
    inside = False
    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i]
        xj, yj = ring[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def point_in_polygon(x, y, rings):
    """rings[0] is the outer boundary and the rest are holes."""
    if not rings or not point_in_ring(x, y, rings[0]):
        return False
    return not any(point_in_ring(x, y, hole) for hole in rings[1:])


def in_area(area, lng, lat):
    ring = area_ring(area)
    if ring:
        return point_in_ring(lng, lat, ring)
    w, s, e, n = circle_bbox(area["lat"], area["lng"], area["radius_km"])
    return w <= lng <= e and s <= lat <= n


# ---------------- protected areas (WDPA) ----------------
def _polygon_layer(base):
    """Finds which layer of the service holds polygons (layer numbers differ between copies)."""
    if base in _layer_cache:
        return _layer_cache[base]
    found = None
    for layer_id in (0, 1, 2):
        try:
            r = httpx.get(f"{base}/{layer_id}", params={"f": "json"}, timeout=30)
            if r.status_code == 200 and r.json().get("geometryType") == "esriGeometryPolygon":
                found = layer_id
                break
        except Exception as ex:
            log.warning("WDPA layer lookup failed: %s", type(ex).__name__)
    _layer_cache[base] = found
    return found


def _parse_protected(features):
    out = []
    for f in features:
        props = {str(k).upper(): v for k, v in (f.get("properties") or {}).items()}
        geom = f.get("geometry") or {}
        status = str(props.get("STATUS") or "")
        if status.lower() == "proposed":
            continue
        if geom.get("type") == "Polygon":
            polys = [geom["coordinates"]]
        elif geom.get("type") == "MultiPolygon":
            polys = geom["coordinates"]
        else:
            continue
        polys = [[[(float(p[0]), float(p[1])) for p in ring] for ring in poly] for poly in polys]
        out.append({"name": str(props.get("NAME") or props.get("ORIG_NAME") or "Protected area"),
                    "desig": str(props.get("DESIG_ENG") or props.get("DESIG") or ""),
                    "iucn": str(props.get("IUCN_CAT") or ""),
                    "polys": polys})
    return out


def fetch_protected(bbox):
    """Protected-area polygons touching bbox. [] means none there; an exception means unreachable."""
    w, s, e, n = bbox
    last = "no service answered"
    for base in WDPA_SERVICES:
        try:
            layer_id = _polygon_layer(base)
            if layer_id is None:
                last = "no polygon layer"
                continue
            r = httpx.get(f"{base}/{layer_id}/query", timeout=60, params={
                "where": "1=1", "geometry": f"{w},{s},{e},{n}",
                "geometryType": "esriGeometryEnvelope", "inSR": 4326,
                "spatialRel": "esriSpatialRelIntersects", "outFields": "*",
                "returnGeometry": "true", "outSR": 4326,
                "maxAllowableOffset": 0.0005, "f": "geojson"})
            if r.status_code != 200:
                last = f"HTTP {r.status_code}"
                continue
            data = r.json()
            if "features" not in data:
                last = "unexpected reply"
                continue
            return _parse_protected(data["features"])
        except Exception as ex:
            last = type(ex).__name__
    raise RuntimeError(f"WDPA unavailable ({last})")


def _dist_to_ring_m(lng, lat, ring):
    cos = math.cos(math.radians(lat))
    best = None
    for i in range(len(ring) - 1):
        x1, y1 = (ring[i][0] - lng) * 111320.0 * cos, (ring[i][1] - lat) * 110574.0
        x2, y2 = (ring[i + 1][0] - lng) * 111320.0 * cos, (ring[i + 1][1] - lat) * 110574.0
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy
        t = 0.0 if l2 == 0 else max(0.0, min(1.0, -(x1 * dx + y1 * dy) / l2))
        d = math.hypot(x1 + t * dx, y1 + t * dy)
        best = d if best is None else min(best, d)
    return best


def locate_protected(lng, lat, pas):
    """{"pa", "inside", "dist_m"} for the protected area containing the point, or the nearest
    one within NEAR_PROTECTED_M. None if there is neither."""
    best = None
    for pa in pas or []:
        if any(point_in_polygon(lng, lat, rings) for rings in pa["polys"]):
            return {"pa": pa, "inside": True, "dist_m": 0.0}
        dists = [_dist_to_ring_m(lng, lat, rings[0]) for rings in pa["polys"] if rings and len(rings[0]) > 1]
        if dists and (best is None or min(dists) < best["dist_m"]):
            best = {"pa": pa, "inside": False, "dist_m": min(dists)}
    if best and best["dist_m"] <= NEAR_PROTECTED_M:
        return best
    return None


def describe_protected(loc):
    """Short text such as 'inside Owo Forest Reserve (Forest Reserve, IUCN VI)'."""
    if not loc:
        return None
    pa = loc["pa"]
    detail = ", ".join(x for x in (pa["desig"], f"IUCN {pa['iucn']}" if pa["iucn"] and pa["iucn"].lower() not in ("not reported", "not applicable", "not assigned") else "") if x)
    label = f"{pa['name']} ({detail})" if detail else pa["name"]
    if loc["inside"]:
        return f"inside {label}"
    return f"{loc['dist_m'] / 1000:.1f} km outside {label}"
    
