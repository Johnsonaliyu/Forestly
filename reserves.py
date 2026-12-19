"""Loads Nigeria's protected areas (forest reserves, national parks, game reserves, ...) from the
WDPA into the protected_areas table, so users can pick one by name instead of drawing it.

Run from GitHub: Actions > Import protected areas > Run workflow.
Or from a file you downloaded from Protected Planet:  python reserves.py --file nigeria.geojson
Add --dry-run to see the summary without writing anything."""
import argparse
import json
import math
import re

import httpx

import geo
from common import log, sb

NIGERIA = (2.6, 4.2, 14.7, 13.9)     # west, south, east, north (rough, same as the API)
MAX_RADIUS_KM = 50                   # the API's limit: 100 km across
MIN_PART_KM2 = 1.0                   # smaller fragments of a multi-part site are left out
MIN_SITE_KM2 = 0.05                  # the API's own minimum (5 hectares)
MAX_POINTS = 1200                    # boundary points kept per area
PAGE = 40
STATES = {
    "AB": "Abia", "AD": "Adamawa", "AK": "Akwa Ibom", "AN": "Anambra", "BA": "Bauchi",
    "BY": "Bayelsa", "BE": "Benue", "BO": "Borno", "CR": "Cross River", "DE": "Delta",
    "EB": "Ebonyi", "ED": "Edo", "EK": "Ekiti", "EN": "Enugu", "FC": "FCT Abuja", "GO": "Gombe",
    "IM": "Imo", "JI": "Jigawa", "KD": "Kaduna", "KN": "Kano", "KT": "Katsina", "KE": "Kebbi",
    "KO": "Kogi", "KW": "Kwara", "LA": "Lagos", "NA": "Nasarawa", "NI": "Niger", "OG": "Ogun",
    "ON": "Ondo", "OS": "Osun", "OY": "Oyo", "PL": "Plateau", "RI": "Rivers", "SO": "Sokoto",
    "TA": "Taraba", "YO": "Yobe", "ZA": "Zamfara"}
NAME_HINTS = ("reserve", "park", "sanctuary", "forest", "game", "wetland", "garden", "reservation")
NO_IUCN = ("", "not reported", "not applicable", "not assigned")


# ---------------- download ----------------
def _query(base, layer, offset, order):
    params = {"where": "ISO3 LIKE '%NGA%' AND STATUS<>'Proposed'", "outFields": "*",
              "returnGeometry": "true", "outSR": 4326, "maxAllowableOffset": 0.001, "f": "geojson",
              "resultOffset": offset, "resultRecordCount": PAGE}
    if order:
        params["orderByFields"] = order
    r = httpx.get(f"{base}/{layer}/query", params=params, timeout=180)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}")
    data = r.json()
    if "features" not in data:
        raise RuntimeError("unexpected reply: " + str(data)[:150])
    return data


def fetch_wdpa():
    last = "no service answered"
    for base in geo.WDPA_SERVICES:
        try:
            layer = geo._polygon_layer(base)
            if layer is None:
                last = "no polygon layer"
                continue
            feats, offset, order = [], 0, "OBJECTID"
            while True:
                try:
                    data = _query(base, layer, offset, order)
                except RuntimeError:
                    if order is None:
                        raise
                    order = None                 # this copy has no OBJECTID field: page without it
                    continue
                got = data["features"]
                feats += got
                log.info("downloaded %d features so far", len(feats))
                more = data.get("exceededTransferLimit") or (data.get("properties") or {}).get("exceededTransferLimit")
                if not got or (len(got) < PAGE and not more):
                    return feats
                offset += len(got)
        except Exception as ex:
            last = f"{type(ex).__name__}: {str(ex)[:150]}"
            log.warning("WDPA service failed (%s)", last)
    raise RuntimeError(f"Could not download the protected areas ({last}). "
                       "Download Nigeria from protectedplanet.net and use --file instead.")


# ---------------- geometry ----------------
def ring_area_km2(ring):
    lat0 = sum(p[1] for p in ring) / len(ring)
    kx, ky = 111.32 * math.cos(math.radians(lat0)), 110.57
    s = sum(ring[i][0] * ring[(i + 1) % len(ring)][1] - ring[(i + 1) % len(ring)][0] * ring[i][1]
            for i in range(len(ring)))
    return abs(s) / 2 * kx * ky


def _dist(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    l2 = dx * dx + dy * dy
    t = 0.0 if l2 == 0 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2))
    return math.hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy))


def douglas_peucker(pts, tol):
    keep = [False] * len(pts)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        i, j = stack.pop()
        far, idx = 0.0, None
        for k in range(i + 1, j):
            d = _dist(pts[k], pts[i], pts[j])
            if d > far:
                far, idx = d, k
        if idx is not None and far > tol:
            keep[idx] = True
            stack += [(i, idx), (idx, j)]
    return [p for p, k in zip(pts, keep) if k]


def simplify(ring):
    """Closed ring with at most MAX_POINTS points."""
    pts = [(float(p[0]), float(p[1])) for p in ring]
    if pts[0] != pts[-1]:
        pts.append(pts[0])
    tol = 0.0008                                    # about 90 m
    while len(pts) > MAX_POINTS:
        pts = douglas_peucker(pts, tol)
        tol *= 1.6
    return pts


def _parts(geom):
    if geom.get("type") == "Polygon":
        polys = [geom["coordinates"]]
    elif geom.get("type") == "MultiPolygon":
        polys = geom["coordinates"]
    else:
        return []
    return [poly[0] for poly in polys if poly and len(poly[0]) >= 4]


# ---------------- rows ----------------
def _num(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def display_name(name, desig):
    low = name.lower()
    if desig and not any(k in low for k in NAME_HINTS):
        return f"{name} {desig}"
    return name


def state_text(sub_loc):
    found = []
    for code in re.findall(r"NG-([A-Z]{2})", str(sub_loc or "")):
        if code in STATES and STATES[code] not in found:
            found.append(STATES[code])
    return ", ".join(found)


def build_rows(features):
    rows = []
    for f in features:
        props = {str(k).upper(): v for k, v in (f.get("properties") or {}).items()}
        if str(props.get("STATUS") or "").lower() == "proposed":
            continue
        name = str(props.get("NAME") or props.get("ORIG_NAME") or "").strip()
        if not name:
            continue
        desig = str(props.get("DESIG_ENG") or props.get("DESIG") or "").strip()
        iucn = str(props.get("IUCN_CAT") or "").strip()
        if iucn.lower() in NO_IUCN:
            iucn = ""
        pid = str(props.get("WDPA_PID") or props.get("WDPAID") or props.get("OBJECTID") or len(rows))
        gis, rep = _num(props.get("GIS_AREA")), _num(props.get("REP_AREA"))
        official = rep if rep and rep > 0 else gis                 # the size the country reported, else the mapped size
        full = display_name(name, desig)
        parts = []
        for ring in _parts(f.get("geometry") or {}):
            km2 = ring_area_km2(ring)
            if km2 >= MIN_SITE_KM2:
                parts.append((km2, ring))
        parts.sort(key=lambda t: -t[0])
        big = [t for t in parts if t[0] >= MIN_PART_KM2] or parts[:1]
        for i, (km2, ring) in enumerate(big, start=1):
            poly = simplify(ring)
            lngs, lats = [p[0] for p in poly], [p[1] for p in poly]
            lat0, lng0 = (min(lats) + max(lats)) / 2, (min(lngs) + max(lngs)) / 2
            if not (NIGERIA[0] <= lng0 <= NIGERIA[2] and NIGERIA[1] <= lat0 <= NIGERIA[3]):
                continue                           # the part of a shared site outside Nigeria
            kx = 111.32 * math.cos(math.radians(lat0))
            half_km = max((max(lats) - min(lats)) * 110.57, (max(lngs) - min(lngs)) * kx) / 2
            rows.append({
                "id": f"{pid}-{i}", "name": full if len(big) == 1 else f"{full} (part {i} of {len(big)})",
                "designation": desig, "iucn": iucn, "state": state_text(props.get("SUB_LOC")),
                "area_km2": round(km2, 1), "lat": round(lat0, 6), "lng": round(lng0, 6),
                "radius_km": max(0.5, round(half_km + 0.05, 1)),
                "polygon": [[round(x, 5), round(y, 5)] for x, y in poly], "source": "wdpa",
                "wdpa_id": str(props.get("WDPAID") or ""), "official_area_km2": official, "gis_area_km2": gis})
    # the same site listed twice: keep the bigger record
    best = {}
    for r in rows:
        key = (r["name"].lower(), round(r["lat"], 1), round(r["lng"], 1))
        if key not in best or r["area_km2"] > best[key]["area_km2"]:
            best[key] = r
    return sorted(best.values(), key=lambda r: r["name"].lower())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", help="GeoJSON downloaded from Protected Planet instead of the web service")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.file:
        with open(args.file, encoding="utf-8") as fh:
            data = json.load(fh)
        features = data["features"] if isinstance(data, dict) else data
    else:
        features = fetch_wdpa()
    rows = build_rows(features)
    too_big = [r for r in rows if r["radius_km"] > MAX_RADIUS_KM]
    log.info("%d protected areas ready (%d features read). %d are over %d km across and cannot be "
             "monitored as one area: %s", len(rows), len(features), len(too_big), MAX_RADIUS_KM * 2,
             ", ".join(r["name"] for r in too_big[:12]) or "none")
    if args.dry_run or not rows:
        return
    for i in range(0, len(rows), 20):
        sb("POST", "protected_areas", {"on_conflict": "id"}, rows[i:i + 20],
           prefer="resolution=merge-duplicates,return=minimal")
    log.info("Saved %d protected areas to Supabase", len(rows))


if __name__ == "__main__":
    main()
