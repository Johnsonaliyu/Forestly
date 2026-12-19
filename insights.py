"""Facts and a short plain-language summary for the forest history card.

The text model never sees the chart. It only receives the numbers computed here, and its
reply is checked against those numbers. If the model fails, is not configured, or uses a
number it was not given, a rule-based sentence built from the same numbers is used instead."""
import os
import re

import httpx

import re

from common import log, sb

THRESHOLD = os.getenv("TREE_THRESHOLD", "30")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
NVIDIA_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
PLANTATION_NOTE = "Hansen counts plantations as forest."


def fmt_ha(v):
    if v >= 100:
        return f"{v:,.0f}"
    return f"{v:.0f}" if v >= 10 else f"{v:.1f}"


def fmt_pct(p):
    return f"{p:.0f}%" if p >= 10 else f"{p:.1f}%"


# ---------------- facts ----------------
def reserve_context(area):
    """The official WDPA record behind an area that was picked from the protected area list.
    Areas saved by name remember their reserve id; older ones are matched by their centre point.
    Returns None for drawn areas or when nothing matches."""
    try:
        cols = "id,name,designation,official_area_km2,gis_area_km2"
        if area.get("reserve_id"):
            rows = sb("GET", "protected_areas", {"id": f"eq.{area['reserve_id']}", "select": cols})
        else:
            rows = sb("GET", "protected_areas", {"lat": f"eq.{area['lat']}", "lng": f"eq.{area['lng']}",
                                                 "select": cols, "limit": "1"})
        if not rows:
            return None
        r = rows[0]
        km2 = r.get("official_area_km2") or r.get("gis_area_km2")
        return {"id": r["id"], "name": r["name"], "designation": r.get("designation"),
                "official_ha": float(km2) * 100 if km2 else None,
                "is_part": bool(re.search(r"\(part \d+ of \d+\)", r["name"] or ""))}
    except Exception:
        log.warning("Could not look up the protected area record")
        return None


def facts_from_rows(rows, reserve=None):
    """Numbers for the tiles, the chart marker and the summary. rows: Hansen rows with
    year, forest_ha, forest_pct and loss_ha. reserve: the WDPA record from reserve_context.
    Returns None when there is not enough data."""
    pts = sorted(((int(r["year"]), float(r["forest_ha"]), r.get("loss_ha"))
                  for r in rows if r.get("forest_ha") is not None), key=lambda t: t[0])
    if len(pts) < 2:
        return None
    y0, f0, _ = pts[0]
    y1, f1, _ = pts[-1]
    lost = max(0.0, f0 - f1)
    losses = [(y, float(l)) for y, _, l in pts if l is not None and y > y0]
    total = sum(l for _, l in losses)
    big = max(losses, key=lambda t: t[1]) if losses else None
    if big and big[1] < 0.05:
        big = None
    r_from = max(y0 + 1, y1 - 4)
    p0 = next((float(r["forest_pct"]) for r in rows if int(r["year"]) == y0 and r.get("forest_pct")), None)
    mapped = f0 / p0 * 100 if p0 and p0 > 0 and f0 > 0 else None        # hectares inside the boundary
    official = (reserve or {}).get("official_ha")
    return {
        "first_year": y0, "first_ha": f0, "last_year": y1, "last_ha": f1,
        "lost_ha": lost, "lost_pct": lost / f0 * 100 if f0 > 0 else None,
        "biggest_year": big[0] if big else None, "biggest_ha": big[1] if big else None,
        "share_pct": big[1] / total * 100 if big and total > 0 else None,
        "recent_from": r_from, "recent_ha": sum(l for y, l in losses if y >= r_from),
        "span_years": y1 - y0,
        "mapped_ha": mapped,
        "forest_share_pct": f0 / mapped * 100 if mapped else None,
        "loss_share_pct": lost / mapped * 100 if mapped else None,
        "official_ha": official,
        "size_diff_pct": (mapped - official) / official * 100 if mapped and official else None,
        "reserve_name": (reserve or {}).get("name"),
        "reserve_is_part": bool((reserve or {}).get("is_part")),
    }


# ---------------- rule-based fallback ----------------
def rule_summary(f):
    if f["first_ha"] <= 0:
        return (f"Hansen shows no tree cover of {THRESHOLD}% or more in this area in "
                f"{f['first_year']}, so there is no forest history to show.")
    first = f"This area had about {fmt_ha(f['first_ha'])} ha of forest in {f['first_year']}"
    if f.get("mapped_ha"):
        first += f", about {fmt_pct(f['forest_share_pct'])} of the {fmt_ha(f['mapped_ha'])} ha inside the boundary"
    out = [first + "."]
    if f.get("official_ha"):
        size = f"The official size of this protected area is about {fmt_ha(f['official_ha'])} ha."
        if f.get("reserve_is_part"):
            size += " This area is one part of it."
        elif f.get("size_diff_pct") is not None and abs(f["size_diff_pct"]) > 10:
            size += f" The mapped boundary differs from that by {abs(f['size_diff_pct']):.0f}%, so the figures are approximate."
        out.append(size)
    concentrated = bool(f["biggest_year"] and (f["share_pct"] or 0) >= 50)
    if f["lost_ha"] < 0.05:
        out.append("Almost none of it has been lost since.")
    elif concentrated:
        out.append(f"Most of the loss came in one year, {f['biggest_year']}, "
                   f"when roughly {fmt_ha(f['biggest_ha'])} ha was cleared.")
    else:
        out.append(f"About {fmt_ha(f['lost_ha'])} ha ({fmt_pct(f['lost_pct'])}) has been lost since, "
                   f"with the biggest drop in {f['biggest_year']} (roughly {fmt_ha(f['biggest_ha'])} ha).")
    if f["recent_ha"] < max(0.05, 0.01 * f["first_ha"]):
        out.append(f"Little has been lost in the last five years, and about "
                   f"{fmt_ha(f['last_ha'])} ha remains in {f['last_year']}.")
    else:
        out.append(f"About {fmt_ha(f['recent_ha'])} ha was lost between {f['recent_from']} and "
                   f"{f['last_year']}, and about {fmt_ha(f['last_ha'])} ha remains.")
    if concentrated:
        out.append("A single large clearing like that often points to farmland or construction, "
                   "but the data alone can't confirm the cause.")
    elif f["lost_ha"] >= 0.05:
        out.append("The data alone can't confirm why the forest was lost.")
    out.append(PLANTATION_NOTE)
    return " ".join(out)


# ---------------- text model ----------------
SYSTEM = (
    "You write the short 'What this means' note on a forest-history card in a Nigerian "
    "forest-monitoring app. The reader is a community member or local official with no "
    "science background.\n"
    "Rules:\n"
    "- Use ONLY the facts in the user message. Do not add any other number, year, place or statistic.\n"
    "- Write 3 to 5 short, plain sentences. No lists, headings, markdown or emojis.\n"
    "- Say how much forest there was at the start, what happened, and how much is left.\n"
    "- Say plainly that satellite figures cannot prove why the forest was lost. If the loss is "
    "concentrated in one year, you may say a sudden clearing like that often points to farmland "
    "or construction, as a possibility only.\n"
    "- Mention that Hansen counts plantations as forest.\n"
    "- If an official size is given, say how much of the protected area was forest. If the facts say the "
    "area is one part of a larger protected area, or that the mapped boundary differs from the official "
    "size, say so in one short clause.\n"
    "- Give no advice and do not mention these rules."
)


def fact_lines(f):
    big = ("none worth reporting" if not f["biggest_year"] else
           f"{f['biggest_year']}, about {fmt_ha(f['biggest_ha'])} ha"
           + (f" ({fmt_pct(f['share_pct'])} of all loss)" if f["share_pct"] is not None else ""))
    pct = f" ({fmt_pct(f['lost_pct'])})" if f["lost_pct"] is not None else ""
    size = []
    if f.get("official_ha"):
        size.append(f"- Official size of the protected area (WDPA): {fmt_ha(f['official_ha'])} ha")
    if f.get("mapped_ha"):
        size.append(f"- Area counted inside the boundary: {fmt_ha(f['mapped_ha'])} ha")
        size.append(f"- Forest in {f['first_year']} was {fmt_pct(f['forest_share_pct'])} of the area counted")
        size.append(f"- Loss since {f['first_year']} equals {fmt_pct(f['loss_share_pct'])} of the area counted")
    if f.get("reserve_is_part"):
        size.append("- This area is one part of a larger protected area, so the official size covers more land")
    elif f.get("size_diff_pct") is not None and abs(f["size_diff_pct"]) > 10:
        size.append(f"- The mapped boundary differs from the official size by {abs(f['size_diff_pct']):.0f}%")
    return "\n".join([
        f"- Data: Hansen Global Forest Change, tree cover of {THRESHOLD}% or more",
        f"- Forest in {f['first_year']}: {fmt_ha(f['first_ha'])} ha",
        f"- Forest in {f['last_year']}: {fmt_ha(f['last_ha'])} ha",
        f"- Lost since {f['first_year']}: {fmt_ha(f['lost_ha'])} ha{pct}",
        f"- Biggest single-year drop: {big}",
        f"- Last five years ({f['recent_from']} to {f['last_year']}): about {fmt_ha(f['recent_ha'])} ha lost",
        f"- Years covered: {f['span_years']}"] + size)


def text_providers():
    out = []
    for name, url, key_env, text_env, vision_env in (
            ("Groq", GROQ_URL, "GROQ_API_KEY", "GROQ_TEXT_MODEL", "GROQ_VISION_MODEL"),
            ("NVIDIA", NVIDIA_URL, "NVIDIA_API_KEY", "NVIDIA_TEXT_MODEL", "NVIDIA_VISION_MODEL")):
        key = os.getenv(key_env, "").strip()
        model = os.getenv(text_env, "").strip() or os.getenv(vision_env, "").strip()
        if key and model:
            out.append((name, url, key, model))
    return out


def clean_reply(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"[*#`_>]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return " ".join(sentences[:5]), len(sentences)


def check_reply(text, f):
    """(ok, reason). Every number in the reply must match one that was supplied."""
    if len(text) < 40 or len(text) > 700 or re.search(r"[<{]|https?:", text):
        return False, "bad length or markup"
    years = {f["first_year"], f["last_year"], f["recent_from"]}
    if f["biggest_year"]:
        years.add(f["biggest_year"])
    values = [f["first_ha"], f["last_ha"], f["lost_ha"], f["recent_ha"], f["span_years"],
              float(THRESHOLD), 5.0]
    for k in ("lost_pct", "biggest_ha", "share_pct", "mapped_ha", "official_ha", "forest_share_pct", "loss_share_pct"):
        if f.get(k) is not None:
            values.append(f[k])
    if f.get("size_diff_pct") is not None:
        values.append(abs(f["size_diff_pct"]))
    for tok in re.findall(r"\d[\d,]*(?:\.\d+)?", text):
        n = float(tok.replace(",", ""))
        if 1900 <= n <= 2100:
            if int(n) not in years:
                return False, f"unsupported year {tok}"
        elif not any(abs(n - v) <= max(0.5, 0.06 * v) for v in values):
            return False, f"unsupported number {tok}"
    return True, ""


def ai_summary(f):
    for name, url, key, model in text_providers():
        try:
            r = httpx.post(url, timeout=60, headers={"Authorization": f"Bearer {key}"},
                           json={"model": model, "temperature": 0.2, "max_tokens": 1500,
                                 "messages": [{"role": "system", "content": SYSTEM},
                                              {"role": "user", "content": "Facts:\n" + fact_lines(f)}]})
            if r.status_code != 200:
                log.warning("%s summary API returned HTTP %s", name, r.status_code)
                continue
            text, n = clean_reply(r.json()["choices"][0]["message"]["content"] or "")
            if n < 2:
                log.warning("%s summary too short", name)
                continue
            ok, why = check_reply(text, f)
            if not ok:
                log.warning("%s summary rejected: %s", name, why)
                continue
            if "plantation" not in text.lower():
                text += " " + PLANTATION_NOTE
            return text
        except Exception as ex:
            log.warning("%s summary failed: %s", name, type(ex).__name__)
    return None


def build_summary(f):
    """(text, written_by_ai). Falls back to the rule-based sentence whenever the model fails."""
    if not f:
        return "", False
    if f["first_ha"] > 0:
        text = ai_summary(f)
        if text:
            return text, True
    return rule_summary(f), False
      
