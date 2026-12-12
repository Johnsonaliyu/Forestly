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

from common import log, sb

MAX_PATCHES = 25            # analyse the largest N loss patches per check
OSM_MAX_RADIUS_KM = 15      # skip OpenStreetMap for very large areas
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
                "d_road", "d_track", "d_place"]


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
    patches, xs, ys = [], [], []

    for rank, k in enumerate(order, start=1):
        lab = k + 1
        sl = slices[k]
        r1, r2 = max(0, sl[0].start - pad), min(H, sl[0].stop + pad)
        c1, c2 = max(0, sl[1].start - pad), min(W, sl[1].stop + pad)
        sub_labels = labels[r1:r2, c1:c2]
        sub = sub_labels == lab
        rows, cols = np.nonzero(labels[sl] == lab)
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
        xs.append(float(recent["x"][cj]))
        ys.append(float(recent["y"][ci]))
        patches.append({
            "rank": rank, "area_ha": float(sizes[k] * pixel_ha), "pixels": int(sizes[k]),
            "elong": elong, "fill": float(rr.size / (h * w)),
            "ndvi_before": mean_of(base["ndvi"]), "ndvi_after": mean_of(recent["ndvi"]),
            "nbr_drop": mean_of(nbr_change),
            "swir_after": mean_of(recent["swir"]), "red_after": mean_of(recent["red"]),
            "crop_ring": crop_ring, "built_ring": built_ring, "tree_ring": tree_ring,
            "water_ring": water_ring, "prev_crop": prev_crop, "prev_tree": prev_tree,
            "_row": ci, "_col": cj,
        })

    lons, lats = transform(crs, "EPSG:4326", xs, ys)
    for p, lng, lat in zip(patches, lons, lats):
        p["lng"], p["lat"] = float(lng), float(lat)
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
    prev_crop, d_place = p["prev_crop"], p["d_place"]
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
        add("farming", 0.5, "small clearing (farming is the most common cause in Africa)")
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

    # fire
    if nbr_d is not None and nbr_d <= T["fire_nbr_drop"] and dark:
        add("fire", 3, "strong burn-index drop and dark, charred-looking ground")
    elif dark:
        add("fire", 1, "dark ground")
    if dark and fill < 0.45 and a >= 3:
        add("fire", 1, "ragged, spreading shape")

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


def summarize(patches, vision):
    by = {}
    for p in patches:
        d = by.setdefault(p["cause"], {"ha": 0.0, "n": 0, "conf": "low"})
        d["ha"] += p["area_ha"]
        d["n"] += 1
        if p["confidence"] == "medium":
            d["conf"] = "medium"
    ranked = sorted(by.items(), key=lambda kv: -kv[1]["ha"])
    lines = ["Likely cause (automatic estimate):"]
    for cause, d in ranked:
        lines.append(f"- {LABELS[cause]}: {d['ha']:.1f} ha in {d['n']} patch(es), {d['conf']} confidence")
    big = patches[0]
    if big["reasons"]:
        lines.append(f"Largest patch ({big['area_ha']:.1f} ha): " + "; ".join(big["reasons"][:3]) + ".")
    if vision:
        lines.append(f"Vision model second opinion: {vision}")
    lines.append("This is an estimate from satellite data, so please verify on the ground.")
    top = f"{LABELS[ranked[0][0]]} ({ranked[0][1]['conf']} confidence)"
    return "\n".join(lines), top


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


def make_chip(base, recent, row, col, half=40, scale=4):
    from PIL import Image, ImageDraw

    H, W = recent["red"].shape
    r1, r2 = max(0, row - half), min(H, row + half)
    c1, c2 = max(0, col - half), min(W, col + half)

    def rgb(comp):
        a = np.stack([comp["red"], comp["green"], comp["blue"]], axis=-1)[r1:r2, c1:c2]
        a = np.nan_to_num(a, nan=0.0)
        a = (np.clip(a / 0.25, 0, 1) ** 0.5 * 255).astype("uint8")   # brighten dark forest
        return np.repeat(np.repeat(a, scale, axis=0), scale, axis=1)

    left, right = rgb(base), rgb(recent)
    gap = np.full((left.shape[0], 6, 3), 255, dtype="uint8")
    img = Image.fromarray(np.concatenate([left, gap, right], axis=1))
    d = ImageDraw.Draw(img)
    d.text((6, 6), "BEFORE", fill=(255, 255, 0))
    d.text((left.shape[1] + 12, 6), "AFTER", fill=(255, 255, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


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


def vision_opinion(base, recent, patch):
    providers = vision_providers()
    if not providers:
        return None
    try:
        b64 = make_chip(base, recent, patch["_row"], patch["_col"])
    except Exception as ex:
        log.warning("Could not build the image chip: %s", type(ex).__name__)
        return None
    prompt = (
        "Two Sentinel-2 true-colour satellite chips of the same place: left is BEFORE, right is "
        "AFTER. A forest-loss patch was detected at the centre. Choose the most likely cause: "
        "farming, logging_or_road, mining, fire, settlement_or_infrastructure, natural, or "
        "unclear. Say unclear if you are not sure. Reply with JSON only: "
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
def analyze_patches(area, mask, pixel_ha, base, recent, catalog, bbox, crs, res):
    landcover, osm = None, None
    try:
        landcover = load_landcover(bbox, crs, res, mask.shape)
    except Exception as ex:
        log.warning("Landcover unavailable (%s): %s", type(ex).__name__, str(ex)[:120])
    if area["radius_km"] <= OSM_MAX_RADIUS_KM:
        try:
            osm = fetch_osm(bbox, area["lat"], area["lng"])
        except Exception as ex:
            log.warning("OpenStreetMap unavailable (%s)", type(ex).__name__)

    patches = extract_patches(mask, pixel_ha, base, recent, crs, res, landcover)
    if not patches:
        return {"patches": [], "summary": "", "top": None, "vision": None}
    for p in patches:
        px, py = to_xy(p["lat"], p["lng"], area["lat"], area["lng"])
        p["d_road"] = dist_to_segments(px, py, osm["roads"]) if osm else None
        p["d_track"] = dist_to_segments(px, py, osm["tracks"]) if osm else None
        p["d_place"] = dist_to_points(px, py, osm["places"]) if osm else None
        p["cause"], p["confidence"], p["reasons"] = classify_patch(p)

    vision = vision_opinion(base, recent, patches[0])
    summary, top = summarize(patches, vision)
    return {"patches": patches, "summary": summary, "top": top, "vision": vision}


def save_patches(area_id, scene_date, patches, vision):
    rows = []
    for p in patches:
        rows.append({
            "area_id": area_id, "scene_date": scene_date, "patch_no": p["rank"],
            "lat": _num(p["lat"]), "lng": _num(p["lng"]), "area_ha": _num(p["area_ha"]),
            "features": {k: _num(p.get(k)) for k in FEATURE_KEYS},
            "cause": p["cause"], "confidence": p["confidence"],
            "reasons": "; ".join(p["reasons"]),
            "vision_opinion": vision if p["rank"] == 1 else None})
    sb("POST", "loss_patches", {"on_conflict": "area_id,scene_date,patch_no"}, rows,
       prefer="resolution=merge-duplicates,return=minimal")
