import httpx
import numpy as np
from scipy import ndimage

OVERPASS_URL = "https://overpass-api.de/api/interpreter"


def near(lat, lng, tag, metres):
    """True/False if OpenStreetMap has such a way nearby, None if the lookup fails."""
    query = f"[out:json][timeout:20];way(around:{metres},{lat},{lng}){tag};out ids 1;"
    try:
        r = httpx.post(OVERPASS_URL, data={"data": query},
                       headers={"User-Agent": "Forestly"}, timeout=30)
        r.raise_for_status()
        return bool(r.json()["elements"])
    except Exception:
        return None


def likely_cause(base, recent, bbox):
    """Rule-based guess for the largest loss patch."""
    from worker import FOREST_NDVI, MIN_PATCH_PIXELS, NBR_DROP, NDVI_DROP

    b_ndvi, b_nbr = base
    r_ndvi, r_nbr = recent
    loss = ((b_ndvi > FOREST_NDVI) & ((r_ndvi - b_ndvi) < NDVI_DROP)
            & ((r_nbr - b_nbr) < NBR_DROP))
    labels, n = ndimage.label(loss)
    sizes = np.bincount(labels.ravel())[1:]
    big = np.flatnonzero(sizes >= MIN_PATCH_PIXELS) + 1
    if big.size == 0:
        return "Unclear"

    patch = labels == big[np.argmax(sizes[big - 1])]
    rows, cols = np.nonzero(patch)
    west, south, east, north = bbox
    lat = north - (rows.mean() / patch.shape[0]) * (north - south)
    lng = west + (cols.mean() / patch.shape[1]) * (east - west)

    small, large = np.linalg.eigvalsh(np.cov(np.vstack([rows, cols])))
    elongated = large / max(small, 0.1) > 12
    ndvi_after = np.median(r_ndvi[patch])
    nbr_after = np.median(r_nbr[patch])
    nbr_change = np.median((r_nbr - b_nbr)[patch])

    if nbr_after < 0.05 and nbr_change < -0.4:
        return "Possibly fire"
    if elongated and near(lat, lng, "[highway]", 200):
        return "Possibly road clearing"
    if ndvi_after < 0.2 and near(lat, lng, "[waterway]", 300):
        return "Possibly mining"
    if big.size >= 5 and sizes[big - 1].max() < 50:
        return "Possibly selective logging"
    if sizes[big - 1].max() >= 25:
        return "Possibly farming"
    return "Unclear"
