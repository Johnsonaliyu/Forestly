import base64
import io
import json
import math
import os
import re
import time

import httpx
import numpy as np
from scipy import ndimage

import firms
import geo
from common import log, sb

MAX_PATCHES = 25            # analyse the largest N loss patches per check
OSM_MAX_RADIUS_KM = 15      # skip OpenStreetMap for very large areas
FIRE_DAYS = 40              # look this far back for NASA fire detections
OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",   # public mirror, tried if the first is busy
]

# Optional vision-model second opinion. Providers are tried in this order, and a provider
# is used only when BOTH its key and its model id are set (as GitHub Actions secrets).
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
NVIDIA_URL = "https://integrate.api.nvidia.com/v1/chat/completions"

# Starting-point thresholds. They are educated guesses: tune them against labelled patches.
T = {
    "crop_ring": 0.25,       # share of cropland in the ring around a patch
    "prev_crop": 0.20,       # share of the patch that was cropland in the 2021 land cover
    "near_place_m": 1500,    # "near a village"
    "small_clearing_ha": 30,
    "thin_elong": 6.0,       # long and thin, like a track
    "thin_max_ha": 15.0,
    "near_road_m": 100,
    "bright_swir": 0.30,     # very bright bare ground
    "bright_red": 0.18,
    "dark_swir": 0.18,       # dark, charred-looking ground
    "dark_red": 0.09,
    "fire_nbr_drop": -0.35,
    "fire_near_m": 1000,     # a NASA fire detection this close counts as evidence of fire
    "built_ring": 0.15,
}

CAUSES = ["farming", "logging_or_road", "mining", "fire", "settlement_or_infrastructure"]
LABELS = {
    "farming": "Farming (clearing for crops)",
    "logging_or_road": "Logging or track building",
    "mining": "Mining or quarrying",
    "fire": "Fire",
    "settlement_or_infrastructure": "Settlement or infrastructure",
    "unclear": "Unclear",
}
FEATURE_KEYS = ["area_ha", "pixels", "elong", "fill", "ndvi_before", "ndvi_after",
                "nbr_drop", "swir_after", "red_after", "crop_ring", "built_ring",
                "tree_ring", "water_ring", "prev_crop", "prev_tree",
                "d_road", "d_track", "d_place", "d_fire"]


def _num(x):
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


# ---------------- distance helpers (metres, local flat approximation) ----------------
def to_xy(lat, lng, lat0, lng0):
    return ((lng - lng0) * 111320.0 * math.cos(math.radians(lat0)), (lat - lat0) * 110574.0)


def dist_to_segments(px, py, segs):
    if segs is None or len(segs) == 0:
        return None
    x1, y1, x2, y2 = segs.T
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    t = np.where(l2 > 0, ((px - x1) * dx + (py - y1) * dy) / np.where(l2 > 0, l2, 1.0), 0.0)
    t = np.clip(t, 0.0, 1.0)
    return float(np.hypot(px - (x1 + t * dx), py - (y1 + t * dy)).min())


def dist_to_points(px, py, pts):
    if pts is None or len(pts) == 0:
        return None
    return float(np.hypot(pts[:, 0] - px, pts[:, 1] - py).min())


# ---------------- context data ----------------
def _overpass(query):
    """Tries each Overpass server twice, because the free public servers are often busy."""
    last = "no response"
    for url in OVERPASS_URLS:
        for _ in range(2):
            try:
                r = httpx.post(url, data={"data": query}, timeout=60,
                               headers={"User-Agent": "ForestWatchNigeria/1.0"})
                if r.status_code == 200:
                    return r.json()
                last = f"HTTP {r.status_code}"
            except Exception as ex:
                last = type(ex).__name__
            time.sleep(4)
    raise RuntimeError(f"Overpass failed ({last})")


def fetch_osm(bbox, lat0, lng0):
    """Roads, tracks and named places from OpenStreetMap (free, no key).
    OSM is patchy in rural Nigeria: a missing road does NOT mean there is no road."""
    w, s, e, n = bbox
    query = (
        '[out:json][timeout:50];('
        f'way["highway"~"^(motorway|trunk|primary|secondary|tertiary|unclassified|residential|track|service)$"]({s},{w},{n},{e});'
        f'node["place"~"^(city|town|village|hamlet|suburb)$"]({s},{w},{n},{e});'
        ');out geom;')
    roads, tracks, places = [], [], []
    for el in _overpass(query).get("elements", []):
        if el.get("type") == "node":
            places.append(to_xy(el["lat"], el["lon"], lat0, lng0))
        elif el.get("type") == "way":
            pts = [to_xy(g["lat"], g["lon"], lat0, lng0) for g in el.get("geometry", [])]
            target = tracks if el.get("tags", {}).get("highway") == "track" else roads
            for a, b in zip(pts[:-1], pts[1:]):
                target.append((a[0], a[1], b[0], b[1]))
    return {"roads": np.array(roads, dtype="float64").reshape(-1, 4),
            "tracks": np.array(tracks, dtype="float64").reshape(-1, 4),
            "places": np.array(places, dtype="float64").reshape(-1, 2)}


def item_year(item):
    if item.datetime:
        return item.datetime.year
    return int(str(item.properties.get("start_datetime", "0"))[:4] or 0)


PC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"


def load_landcover(bbox, crs, res, shape):
    """ESA WorldCover (2021) from Microsoft Planetary Computer, free and keyless.
    Codes: 10 trees, 40 cropland, 50 built-up, 60 bare, 80 water."""
    import planetary_computer
    from odc.stac import configure_rio, load
    from pystac_client import Client

    configure_rio(cloud_defaults=True, aws={"aws_unsigned": True})
    pc = Client.open(PC_URL, modifier=planetary_computer.sign_inplace)
    items = list(pc.search(collections=["esa-worldcover"], bbox=bbox).items())
    if not items:
        return None
    newest = max(item_year(i) for i in items)
    items = [i for i in items if item_year(i) == newest]
    ds = load(items, bands=["map"], bbox=bbox, resolution=res, crs=crs, resampling="nearest")
    arr = ds["map"].values
    arr = arr[0] if arr.ndim == 3 else arr
    return arr if arr.shape == shape else None


# ---------------- patch outlines ----------------
def trace_rings(mask):
    """Outlines of a boolean patch mask as lists of (col, row) pixel-corner vertices.
    Outer boundaries have positive area, holes negative."""
    rows, cols = np.nonzero(mask)
    cells = set(zip(rows.tolist(), cols.tolist()))
    nxt = {}

    def add(a, b):
        nxt.setdefault(a, []).append(b)

    for r, c in cells:
        if (r - 1, c) not in cells:
            add((c, r), (c + 1, r))
        if (r, c + 1) not in cells:
            add((c + 1, r), (c + 1, r + 1))
        if (r + 1, c) not in cells:
            add((c + 1, r + 1), (c, r + 1))
        if (r, c - 1) not in cells:
            add((c, r + 1), (c, r))
    loops = []
    while nxt:
        start = next(iter(nxt))
        loop, cur = [start], start
        while True:
            outs = nxt.get(cur)
            if not outs:
                break
            step = outs.pop()
            if not outs:
                del nxt[cur]
            if step == start:
                break
            loop.append(step)
            cur = step
        if len(loop) >= 3:
            loops.append(loop)
    return loops


def simplify_loop(loop):
    """Drops vertices that sit on a straight line."""
    out, n = [], len(loop)
    for i in range(n):
        a, b, c = loop[i - 1], loop[i], loop[(i + 1) % n]
        if (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]) != 0:
            out.append(b)
    return out


def loop_area(loop):
    s = 0.0
    for i in range(len(loop)):
        x1, y1 = loop[i]
        x2, y2 = loop[(i + 1) % len(loop)]
        s += x1 * y2 - x2 * y1
    return s / 2.0


# ---------------- patch features ----------------
def extract_patches(mask, pixel_ha, base, recent, crs, res, landcover):
    from rasterio.warp import transform

    H, W = mask.shape
    labels, n = ndimage.label(mask)
    if n == 0:
        return []
    sizes = ndimage.sum(mask, labels, np.arange(1, n + 1))
    slices = ndimage.find_objects(labels)
    order = np.argsort(sizes)[::-1][:MAX_PATCHES]
    nbr_change = recent["nbr"] - base["nbr"]
    pad = max(2, int(round(300.0 / res)))        # look 300 m around each patch
    gx, gy = recent["x"], recent["y"]
    dx = float(gx[1] - gx[0]) if len(gx) > 1 else float(res)
    dy = float(gy[1] - gy[0]) if len(gy) > 1 else -float(res)
    x0, y0 = float(gx[0]) - dx / 2.0, float(gy[0]) - dy / 2.0   # outer corner of pixel (0, 0)
    patches, xs, ys, proj_rings = [], [], [], []

    for rank, k in enumerate(order, start=1):
        lab = k + 1
        sl = slices[k]
        r1, r2 = max(0, sl[0].start - pad), min(H, sl[0].stop + pad)
        c1, c2 = max(0, sl[1].start - pad), min(W, sl[1].stop + pad)
        sub_labels = labels[r1:r2, c1:c2]
        sub = sub_labels == lab
        local = labels[sl] == lab
        rows, cols = np.nonzero(local)
        rr, cc = rows + sl[0].start, cols + sl[1].start
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start

        # elongation from the spread of the pixel coordinates (works for diagonal lines too)
        if rr.size >= 3:
            ev = np.sort(np.linalg.eigvalsh(np.cov(np.vstack([rr, cc]))))
            elong = min(50.0, math.sqrt(max(ev[1], 1e-6) / max(ev[0], 1e-6)))
        else:
            elong = 1.0

        def mean_of(arr):
            v = arr[rr, cc]
            v = v[np.isfinite(v)]
            return float(v.mean()) if v.size else None

        crop_ring = built_ring = tree_ring = water_ring = prev_crop = prev_tree = None
        if landcover is not None:
            ring = ndimage.binary_dilation(sub, iterations=pad) & (sub_labels == 0)
            lc_ring = landcover[r1:r2, c1:c2][ring]
            if lc_ring.size:
                crop_ring = float((lc_ring == 40).mean())
                built_ring = float((lc_ring == 50).mean())
                tree_ring = float((lc_ring == 10).mean())
                water_ring = float((lc_ring == 80).mean())
            lc_in = landcover[rr, cc]
            prev_crop = float((lc_in == 40).mean())
            prev_tree = float((lc_in == 10).mean())

        ci, cj = int(rr.mean()), int(cc.mean())
        xs.append(float(gx[cj]))
        ys.append(float(gy[ci]))

        # outline in projected coordinates (outer boundaries only, holes are ignored)
        rings = []
        for loop in trace_rings(local):
            if loop_area(loop) > 0:
                loop = simplify_loop(loop)
                rings.append([(x0 + (c + sl[1].start) * dx, y0 + (r + sl[0].start) * dy) for c, r in loop])
        proj_rings.append(rings)

        patches.append({
            "rank": rank, "area_ha": float(sizes[k] * pixel_ha), "pixels": int(sizes[k]),
            "elong": elong, "fill": float(rr.size / (h * w)),
            "ndvi_before": mean_of(base["ndvi"]), "ndvi_after": mean_of(recent["ndvi"]),
            "nbr_drop": mean_of(nbr_change),
            "swir_after": mean_of(recent["swir"]), "red_after": mean_of(recent["red"]),
            "crop_ring": crop_ring, "built_ring": built_ring, "tree_ring": tree_ring,
            "water_ring": water_ring, "prev_crop": prev_crop, "prev_tree": prev_tree,
            "_row": ci, "_col": cj, "_h": h, "_w": w,
        })

    # one coordinate conversion for every centroid and every outline vertex
    all_x, all_y = list(xs), list(ys)
    for rings in proj_rings:
        for ring in rings:
            all_x.extend(p[0] for p in ring)
            all_y.extend(p[1] for p in ring)
    lons, lats = transform(crs, "EPSG:4326", all_x, all_y)
    ptr = len(patches)
    for i, (p, rings) in enumerate(zip(patches, proj_rings)):
        p["lng"], p["lat"] = float(lons[i]), float(lats[i])
        polys = []
        for ring in rings:
            pts = [[round(float(lons[ptr + j]), 5), round(float(lats[ptr + j]), 5)] for j in range(len(ring))]
            ptr += len(ring)
            pts.append(pts[0])
            polys.append([pts])
        if len(polys) == 1:
            p["geometry"] = {"type": "Polygon", "coordinates": polys[0]}
        elif polys:
            p["geometry"] = {"type": "MultiPolygon", "coordinates": polys}
        else:
            p["geometry"] = None
    return patches


# ---------------- rule-based classifier ----------------
def classify_patch(p):
    score = {c: 0.0 for c in CAUSES}
    why = {c: [] for c in CAUSES}

    def add(cause, pts, text):
        score[cause] += pts
        why[cause].append(text)

    a, el, fill = p["area_ha"], p["elong"], p["fill"]
    swir, red, ndvi_a, nbr_d = p["swir_after"], p["red_after"], p["ndvi_after"], p["nbr_drop"]
    crop, built, tree, water = p["crop_ring"], p["built_ring"], p["tree_ring"], p["water_ring"]
    prev_crop, d_place, d_fire = p["prev_crop"], p["d_place"], p.get("d_fire")
    road_d = [d for d in (p["d_road"], p["d_track"]) if d is not None]
    near_road = min(road_d) if road_d else None
    have_bands = swir is not None and red is not None
    bright = (have_bands and swir >= T["bright_swir"] and red >= T["bright_red"]
              and (ndvi_a is None or ndvi_a <= 0.15))
    dark = have_bands and swir <= T["dark_swir"] and red <= T["dark_red"]

    # farming
    if crop is not None and crop >= T["crop_ring"]:
        add("farming", 2, f"{crop * 100:.0f}% of the surroundings is cropland")
    if prev_crop is not None and prev_crop >= T["prev_crop"]:
        add("farming", 2, "was cropland or fallow in the 2021 land cover")
    if d_place is not None and d_place <= T["near_place_m"]:
        add("farming", 1, f"{d_place:.0f} m from a mapped village")
    if a <= T["small_clearing_ha"]:
        add("farming", 0.5, "small clearing")
    if fill >= 0.5 and el < 3 and a >= 0.5:
        add("farming", 0.5, "compact, field-like shape")

    # logging or track building
    if el >= T["thin_elong"] and a <= T["thin_max_ha"]:
        add("logging_or_road", 3, "long thin shape, like a track")
    if near_road is not None and near_road <= T["near_road_m"]:
        add("logging_or_road", 2 if el >= 2.5 else 1, f"{near_road:.0f} m from a mapped road or track")
    if tree is not None and tree >= 0.7 and (crop or 0) < 0.1 and (built or 0) < 0.05:
        add("logging_or_road", 1, "surrounded by forest, away from fields")

    # mining or quarrying
    if bright:
        add("mining", 1.5, "very bright bare ground")
        if water is not None and water >= 0.05:
            add("mining", 2, "next to water")

    # fire: a NASA detection is real evidence, dark ground alone is only a weak hint
    if d_fire is not None and d_fire <= T["fire_near_m"]:
        add("fire", 4, f"NASA satellite detected active fire {d_fire:.0f} m away")
    if nbr_d is not None and nbr_d <= T["fire_nbr_drop"] and dark:
        add("fire", 1.5, "strong burn-index drop and dark ground")
    elif dark:
        add("fire", 0.5, "dark ground")
    if dark and fill < 0.45 and a >= 3:
        add("fire", 0.5, "ragged, spreading shape")

    # settlement or infrastructure
    if built is not None and built >= T["built_ring"]:
        add("settlement_or_infrastructure", 3, "next to built-up land")
    if d_place is not None and d_place <= 300:
        add("settlement_or_infrastructure", 2, f"{d_place:.0f} m from a mapped place")
    if bright and fill >= 0.6 and a <= 20:
        add("settlement_or_infrastructure", 1, "bright, compact cleared block")

    ranked = sorted(score.items(), key=lambda kv: -kv[1])
    (top, top_s), (second, second_s) = ranked[0], ranked[1]
    if top_s < 2:
        return "unclear", "low", ["not enough evidence either way"]
    if top_s - second_s < 1:
        return "unclear", "low", [f"mixed signals: {LABELS[top].lower()} and {LABELS[second].lower()} look equally likely"]
    conf = "medium" if top_s >= 4 and top_s - second_s >= 2 else "low"
    return top, conf, why[top]


def protected_info(patches):
    inside = [p for p in patches if p.get("pa_inside")]
    if inside:
        return {"inside_n": len(inside), "inside_ha": sum(p["area_ha"] for p in inside),
                "names": sorted({p["pa_text"] for p in inside})}
    near = [p for p in patches if p.get("pa_text")]
    return {"near": near[0]["pa_text"]} if near else None


def summarize(patches, vision):
    """Returns (report, top). The report is structured data; messages.py turns it into text."""
    by = {}
    for p in patches:
        d = by.setdefault(p["cause"], {"ha": 0.0, "n": 0, "conf": "low"})
        d["ha"] += p["area_ha"]
        d["n"] += 1
        if p["confidence"] == "medium":
            d["conf"] = "medium"
    ranked = sorted(by.items(), key=lambda kv: -kv[1]["ha"])
    top_cause, top_d = ranked[0]
    # the reasons come from the largest patch that has the winning cause
    lead = next((p for p in patches if p["cause"] == top_cause), patches[0])
    report = {
        "top_label": LABELS[top_cause], "top_conf": top_d["conf"],
        "breakdown": [{"label": LABELS[c], "ha": d["ha"], "n": d["n"]} for c, d in ranked],
        "why": lead["reasons"][:3],
        "protected": protected_info(patches),
        "ai": vision,
    }
    return report, f"{LABELS[top_cause]} ({top_d['conf']} confidence)"


# ---------------- before / after picture ----------------
def chip_png(base, recent, mask, patch):
    """One PNG: BEFORE on the left, AFTER on the right, detected loss outlined in red."""
    from PIL import Image, ImageDraw, ImageFont

    row, col = patch["_row"], patch["_col"]
    H, W = recent["red"].shape
    half = int(min(80, max(30, 2 * max(patch.get("_h", 10), patch.get("_w", 10)) + 12)))
    scale = max(3, 400 // (2 * half))
    r1, r2 = max(0, row - half), min(H, row + half)
    c1, c2 = max(0, col - half), min(W, col + half)

    def rgb(comp):
        a = np.stack([comp["red"], comp["green"], comp["blue"]], axis=-1)[r1:r2, c1:c2]
        bad = ~np.isfinite(a).all(axis=-1)
        a = np.nan_to_num(a, nan=0.0)
        a = (np.clip(a / 0.25, 0, 1) ** 0.5 * 255).astype("uint8")   # brighten dark forest
        a[bad] = (70, 70, 70)                                          # masked cloud shows grey
        return a

    def up(a):
        return np.repeat(np.repeat(a, scale, axis=0), scale, axis=1)

    big = up(mask[r1:r2, c1:c2])
    edge = big & ~ndimage.binary_erosion(big, iterations=2)
    left, right = up(rgb(base)), up(rgb(recent))
    left[edge] = (255, 40, 40)
    right[edge] = (255, 40, 40)
    gap = np.full((left.shape[0], 8, 3), 255, dtype="uint8")
    img = Image.fromarray(np.concatenate([left, gap, right], axis=1))
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default(size=18)
    except TypeError:
        font = ImageFont.load_default()
    pw = left.shape[1]
    for x0, text in ((0, "BEFORE"), (pw + 8, "AFTER")):
        d.rectangle([x0 + 4, 4, x0 + 4 + 12 * len(text) + 8, 28], fill=(0, 0, 0))
        d.text((x0 + 8, 6), text, fill=(255, 255, 0), font=font)
    return _to_png(img)


# ---------------- sharper before / after picture (10 m crop around the biggest patch) ----------------
CHIP_RES = 10            # metres per pixel, the satellite's own detail
CHIP_SCENES = 5          # clearest scenes per side, merged with a median


def _gamma_rgb(red, green, blue):
    """Reflectance arrays to an 8-bit picture. Pixels with no clear view stay grey."""
    a = np.stack([red, green, blue], axis=-1)
    bad = ~np.isfinite(a).all(axis=-1)
    a = np.nan_to_num(a, nan=0.0)
    a = (np.clip(a / 0.25, 0, 1) ** 0.5 * 255).astype("uint8")   # brighten dark forest
    a[bad] = (70, 70, 70)
    return a


def _load_rgb(items, chip_bbox, crs, label):
    """Median true-colour picture at 10 m over the clear pixels of the given scenes."""
    from odc.stac import load

    from s2 import log_items, refl_stack

    items = items[:CHIP_SCENES]
    ds = load(items, bands=["red", "green", "blue", "scl"], bbox=chip_bbox,
              resolution=CHIP_RES, crs=crs, groupby="solar_day")
    clear = ~ds.scl.isin([0, 1, 3, 8, 9, 10])
    log_items(items, label)
    r = refl_stack(ds, clear, label, ["red", "green", "blue"])

    def med(a):
        return a.median("time", skipna=True).values

    return _gamma_rgb(med(r["red"]), med(r["green"]), med(r["blue"])), ds.x.values, ds.y.values


def _mask_on_grid(mask, grid, xs, ys):
    """Looks up the coarse detection mask for every pixel of the finer picture grid."""
    gx, gy = np.asarray(grid["x"], dtype="float64"), np.asarray(grid["y"], dtype="float64")
    dx, dy = gx[1] - gx[0], gy[1] - gy[0]
    ci = np.round((np.asarray(xs, dtype="float64") - gx[0]) / dx).astype(int)
    ri = np.round((np.asarray(ys, dtype="float64") - gy[0]) / dy).astype(int)
    out = np.zeros((len(ys), len(xs)), dtype=bool)
    rok, cok = (ri >= 0) & (ri < mask.shape[0]), (ci >= 0) & (ci < mask.shape[1])
    out[np.ix_(rok, cok)] = mask[np.ix_(ri[rok], ci[cok])]
    return out


def render_chip(left, right, loss):
    """Smoothly enlarged BEFORE / AFTER side by side, red outline on the detected loss."""
    from PIL import Image, ImageDraw, ImageFont

    h, w = left.shape[:2]
    scale = max(1, math.ceil(400 / max(h, w)))
    size = (w * scale, h * scale)

    def big(a):
        return np.asarray(Image.fromarray(a).resize(size, Image.BICUBIC)).copy()

    lbig, rbig = big(left), big(right)
    up = np.repeat(np.repeat(loss, scale, axis=0), scale, axis=1)
    edge = up & ~ndimage.binary_erosion(up, iterations=2)
    lbig[edge] = (255, 40, 40)
    rbig[edge] = (255, 40, 40)
    gap = np.full((lbig.shape[0], 8, 3), 255, dtype="uint8")
    img = Image.fromarray(np.concatenate([lbig, gap, rbig], axis=1))
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default(size=18)
    except TypeError:
        font = ImageFont.load_default()
    for x0, text in ((0, "BEFORE"), (lbig.shape[1] + 8, "AFTER")):
        d.rectangle([x0 + 4, 4, x0 + 4 + 12 * len(text) + 8, 28], fill=(0, 0, 0))
        d.text((x0 + 8, 6), text, fill=(255, 255, 0), font=font)
    return _to_png(img)


def sharp_chip_png(patch, mask, grid, base_items, recent_items, crs, res):
    """Same picture as chip_png, but from a small 10 m crop instead of the coarse check grid."""
    extent_m = max(patch.get("_h", 10), patch.get("_w", 10)) * res
    half_m = min(1500.0, max(500.0, extent_m * 1.5 + 150.0))
    chip_bbox = geo.circle_bbox(patch["lat"], patch["lng"], half_m / 1000.0)
    left, _, _ = _load_rgb(base_items, chip_bbox, crs, "picture before")
    right, xs, ys = _load_rgb(recent_items, chip_bbox, crs, "picture after")
    if left.shape != right.shape:                      # different footprints: do not guess
        raise ValueError("before and after pictures differ in size")
    return render_chip(left, right, _mask_on_grid(mask, grid, xs, ys))


def _to_png(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ---------------- optional vision-model second opinion (Groq, then NVIDIA) ----------------
def vision_providers():
    out = []
    for name, url, key_env, model_env in (
            ("Groq", GROQ_URL, "GROQ_API_KEY", "GROQ_VISION_MODEL"),
            ("NVIDIA", NVIDIA_URL, "NVIDIA_API_KEY", "NVIDIA_VISION_MODEL")):
        key, model = os.getenv(key_env, "").strip(), os.getenv(model_env, "").strip()
        if key and model:
            out.append((name, url, key, model))
    return out


def parse_opinion(text):
    """Pulls the JSON answer out of the reply, ignoring any <think> block or code fences."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"\{.*\}", text, flags=re.S)
    if m:
        try:
            j = json.loads(m.group(0))
            if isinstance(j, dict):
                return f"{j.get('cause', 'unclear')} ({j.get('confidence', 'low')}): {j.get('reason', '')}"[:300]
        except ValueError:
            pass
    return text.replace("```json", "").replace("```", "").strip()[:300] or None


def vision_opinion(png):
    providers = vision_providers()
    if not providers or not png:
        return None
    b64 = base64.b64encode(png).decode()
    prompt = (
        "Two Sentinel-2 true-colour satellite chips of the same place: left is BEFORE, right is "
        "AFTER. The red outline marks a forest-loss patch detected by an algorithm on a coarse "
        "grid, so it looks blocky. Choose the "
        "most likely cause: farming, logging_or_road, mining, fire, settlement_or_infrastructure, "
        "natural, or unclear. Say unclear if you are not sure. Reply with JSON only: "
        '{"cause": "...", "confidence": "low or medium", "reason": "one short sentence"}')
    for name, url, key, model in providers:
        try:
            r = httpx.post(
                url, timeout=60, headers={"Authorization": f"Bearer {key}"},
                json={"model": model, "temperature": 0, "max_tokens": 600,
                      "messages": [{"role": "user", "content": [
                          {"type": "text", "text": prompt},
                          {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]}]})
            if r.status_code != 200:
                log.warning("%s vision API returned HTTP %s", name, r.status_code)
                continue
            opinion = parse_opinion(r.json()["choices"][0]["message"]["content"] or "")
            if opinion:
                return f"{opinion} [{name}]"
        except Exception as ex:
            log.warning("%s vision opinion failed: %s", name, type(ex).__name__)
    return None


# ---------------- main entry points ----------------
def nearest_fire_m(lng, lat, hotspots):
    if hotspots is None or len(hotspots) == 0:
        return None
    cos = math.cos(math.radians(lat))
    return float(np.hypot((hotspots[:, 0] - lng) * 111320.0 * cos, (hotspots[:, 1] - lat) * 110574.0).min())


def analyze_patches(area, mask, pixel_ha, base, recent, catalog, bbox, crs, res,
                    base_items=None, recent_items=None):
    landcover, osm, pas, hotspots = None, None, None, None
    try:
        landcover = load_landcover(bbox, crs, res, mask.shape)
    except Exception as ex:
        log.warning("Landcover unavailable (%s): %s", type(ex).__name__, str(ex)[:120])
    if area["radius_km"] <= OSM_MAX_RADIUS_KM:
        try:
            osm = fetch_osm(bbox, area["lat"], area["lng"])
        except Exception as ex:
            log.warning("OpenStreetMap unavailable (%s)", type(ex).__name__)
    try:
        pas = geo.fetch_protected(bbox)
    except Exception as ex:
        log.warning("Protected areas unavailable (%s)", str(ex)[:100])
    key = os.getenv("FIRMS_MAP_KEY", "").strip()
    if key:
        try:
            rows, errors = firms.fetch_hotspots(key, bbox, days=FIRE_DAYS)
            if rows or not errors:     # no rows AND no errors means "no fires", not "unknown"
                hotspots = np.array([(r["longitude"], r["latitude"]) for r in rows],
                                    dtype="float64").reshape(-1, 2)
        except Exception as ex:
            log.warning("Fire data unavailable (%s)", type(ex).__name__)

    patches = extract_patches(mask, pixel_ha, base, recent, crs, res, landcover)
    if not patches:
        return {"patches": [], "report": None, "top": None, "vision": None, "image": None,
                "protected": None}
    for p in patches:
        px, py = to_xy(p["lat"], p["lng"], area["lat"], area["lng"])
        p["d_road"] = dist_to_segments(px, py, osm["roads"]) if osm else None
        p["d_track"] = dist_to_segments(px, py, osm["tracks"]) if osm else None
        p["d_place"] = dist_to_points(px, py, osm["places"]) if osm else None
        p["d_fire"] = nearest_fire_m(p["lng"], p["lat"], hotspots)
        loc = geo.locate_protected(p["lng"], p["lat"], pas) if pas else None
        p["pa_text"] = geo.describe_protected(loc)
        p["pa_inside"] = bool(loc and loc["inside"])
        p["cause"], p["confidence"], p["reasons"] = classify_patch(p)

    png = None
    if base_items and recent_items:
        try:
            png = sharp_chip_png(patches[0], mask, recent, base_items, recent_items, crs, res)
        except Exception as ex:
            log.warning("Sharp before/after picture failed (%s: %s), using the coarse one",
                        type(ex).__name__, str(ex)[:100])
    if png is None:
        try:
            png = chip_png(base, recent, mask, patches[0])
        except Exception as ex:
            log.warning("Could not build the before/after picture (%s)", type(ex).__name__)
    vision = vision_opinion(png)
    report, top = summarize(patches, vision)
    inside = sorted({p["pa_text"] for p in patches if p["pa_inside"]})
    return {"patches": patches, "report": report, "top": top, "vision": vision, "image": png,
            "protected": "; ".join(inside) or None}


def save_patches(area_id, scene_date, patches, vision):
    """Stores the patches and returns {patch_no: id} so Telegram buttons can point at them."""
    rows = []
    for p in patches:
        rows.append({
            "area_id": area_id, "scene_date": scene_date, "patch_no": p["rank"],
            "lat": _num(p["lat"]), "lng": _num(p["lng"]), "area_ha": _num(p["area_ha"]),
            "features": {k: _num(p.get(k)) for k in FEATURE_KEYS},
            "cause": p["cause"], "confidence": p["confidence"],
            "reasons": "; ".join(p["reasons"]), "geometry": p.get("geometry"),
            "protected_area": p.get("pa_text"), "fire_near_m": _num(p.get("d_fire")),
            "vision_opinion": vision if p["rank"] == 1 else None})
    # remove leftovers of an earlier run on the same date that had more patches (unlabelled only)
    sb("DELETE", "loss_patches", {"area_id": f"eq.{area_id}", "scene_date": f"eq.{scene_date}",
                                  "patch_no": f"gt.{len(rows)}", "label": "is.null"})
    back = sb("POST", "loss_patches",
              {"on_conflict": "area_id,scene_date,patch_no", "select": "id,patch_no"}, rows,
              prefer="resolution=merge-duplicates,return=representation") or []
    return {r["patch_no"]: r["id"] for r in back}
                    
