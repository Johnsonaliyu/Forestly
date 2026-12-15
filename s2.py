"""Sentinel-2 helpers shared by the loss detection (worker.py) and the picture (cause.py).

Why this exists: Sentinel-2 scenes processed after January 2022 store pixel values with a +1000
offset, older ones do not. A wrong guess turns dark forest into reflectance 0 (pure black), which
then looks like vegetation loss. So the offset is chosen per scene from the data itself, pixels
that are black in all three visible bands are treated as no data, and everything is logged."""
import numpy as np

from common import log

DN_OFFSET = 1000.0
OFFSET_CUTOFF = 900.0    # median red below this on a clear scene means no offset was applied
ZERO_EPS = 0.002         # reflectance this low in red, green AND blue is not real ground


def log_items(items, label):
    """One log line per scene: date, processing baseline and the offset the catalogue declares."""
    for it in items[:12]:
        try:
            p = it.properties
            red = it.assets.get("red")
            band = ((red.extra_fields.get("raster:bands") or [{}])[0]) if red else {}
            log.info("%s scene %s %s cloud=%s baseline=%s version=%s catalogue offset=%s scale=%s",
                     label, it.id, str(it.datetime)[:10], p.get("eo:cloud_cover"),
                     p.get("s2:processing_baseline"), p.get("processing:version"),
                     band.get("offset"), band.get("scale"))
        except Exception:
            log.info("%s scene %s (details unavailable)", label, getattr(it, "id", "?"))


def slice_offsets(ds, clear, label):
    """DN offset for each time slice, shape (time, 1, 1): 1000 if the scene carries the
    post-2022 offset, else 0. Decided by the median red value over its clear pixels."""
    offsets = []
    for t in range(ds.sizes["time"]):
        red = ds.red.isel(time=t).values.astype("float32")
        ok = clear.isel(time=t).values & (red > 0)
        med = float(np.median(red[ok])) if ok.any() else float("nan")
        off = DN_OFFSET if (np.isnan(med) or med >= OFFSET_CUTOFF) else 0.0
        offsets.append(off)
        log.info("%s slice %s: %.0f%% clear, median red DN %s -> offset %.0f", label,
                 str(ds.time.values[t])[:10], 100.0 * float(ok.mean()),
                 "n/a" if np.isnan(med) else f"{med:.0f}", off)
    return np.array(offsets, dtype="float32")[:, None, None]


def refl_stack(ds, clear, label, bands):
    """{band: reflectance DataArray}, NaN wherever the pixel is cloud, no data, or black in
    red, green and blue together."""
    offsets = slice_offsets(ds, clear, label)
    ok = clear
    refl = {}
    for b in bands:
        ok = ok & (ds[b] > 0)
        refl[b] = ((ds[b].astype("float32") - offsets) / 10000.0).clip(min=0)
    vis = [b for b in ("red", "green", "blue") if b in bands]
    if len(vis) == 3:
        black = (refl["red"] <= ZERO_EPS) & (refl["green"] <= ZERO_EPS) & (refl["blue"] <= ZERO_EPS)
        n_clear = float(clear.sum())
        log.info("%s: %.1f%% of clear pixels were black in all visible bands and were dropped",
                 label, 100.0 * float((black & ok).sum()) / max(n_clear, 1.0))
        ok = ok & ~black
    return {b: refl[b].where(ok) for b in bands}
          
