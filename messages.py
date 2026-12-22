"""Telegram message layouts. Telegram HTML mode: <b>, <i> and <a href>. Standard library only."""
import re
from datetime import date, datetime, timedelta, timezone
from html import escape


def e(x):
    return escape(str(x), quote=False)


def fmt_ha(x):
    return f"{x:.1f}"


def plural(n, one, many):
    return f"{n} {one if n == 1 else many}"


def all_clear(name, loss_ha):
    return f"✅ <b>{e(name)}</b>\nNo significant forest loss found ({fmt_ha(loss_ha)} ha)."


def notice(name, text):
    return f"ℹ️ <b>{e(name)}</b>\n{e(text)}"


def _short(text, limit=150):
    text = re.sub(r"\s*\[[A-Za-z]+\]\s*$", "", text or "").strip()   # drop the "[Groq]" tag
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0].rstrip(",;:. ") + "…"


def _days(i):
    """'6 to 11 Dec', '28 Nov to 6 Dec' or '6 Dec' from an imagery record."""
    a, b = date.fromisoformat(i["from"]), date.fromisoformat(i["to"])
    if a == b:
        return f"{a.day} {a:%b}"
    if a.month == b.month:
        return f"{a.day} to {b.day} {b:%b}"
    return f"{a.day} {a:%b} to {b.day} {b:%b}"


def _scenes(n):
    return f"{n} scene{'' if n == 1 else 's'}"


def imagery_lines(im):
    """Two short lines about the satellite pictures behind an alert."""
    if not im or not im.get("after") or not im.get("before"):
        return None
    a, b = im["after"], im["before"]
    sats = ", ".join(sorted(set(a.get("satellites", [])) | set(b.get("satellites", [])))) or "Sentinel-2"
    lines = [f"🛰 <b>Images:</b> {e(sats)} · after {_days(a)} ({_scenes(a['scenes'])}), "
             f"before {_days(b)} ({_scenes(b['scenes'])})"]
    if a.get("clear_pct") is not None and b.get("clear_pct") is not None:
        lines.append(f"☁ Clear view of the area: {a['clear_pct']:.0f}% after, {b['clear_pct']:.0f}% before")
    return "\n".join(lines)


def loss_alert(name, loss_ha, map_link, res_m, cause=None, passes=None, manual=False, imagery=None):
    """The forest loss message. `cause` is the report dict from cause.summarize, or None."""
    if manual:
        head = ["🌳 <b>Forest check</b>", f"<b>{e(name)}</b>",
                "Manual check · not yet confirmed on a second pass"]
    else:
        head = ["🌳 <b>Forest loss alert</b>", f"<b>{e(name)}</b>",
                f"Seen on {passes} recent satellite passes"]
    blocks = ["\n".join(head),
              f"📉 <b>{fmt_ha(loss_ha)} ha</b> of possible forest loss\n"
              f'📍 <a href="{map_link}">{"Open the largest loss patch on map" if cause else "Open the area on map"}</a>']

    if cause:
        prot = cause.get("protected")
        if prot and prot.get("inside_n"):
            blocks.append(
                f"🛡 <b>Inside a protected area:</b> {e('; '.join(prot['names']))}\n"
                f"{fmt_ha(prot['inside_ha'])} ha in {plural(prot['inside_n'], 'patch', 'patches')}. "
                "Consider telling the managing authority (forestry department or park service).")
        elif prot and prot.get("near"):
            blocks.append(f"🛡 <b>Near a protected area:</b> {e(prot['near'])}")

        lines = [f"🔎 <b>Most likely:</b> {e(cause['top_label'])} · {e(cause['top_conf'])} confidence"]
        for b in cause["breakdown"][:5]:
            lines.append(f"• {e(b['label'])}: {fmt_ha(b['ha'])} ha in {plural(b['n'], 'patch', 'patches')}")
        rest = loss_ha - sum(b["ha"] for b in cause["breakdown"])
        if rest >= 0.05:
            lines.append(f"• Smaller patches not analysed: {fmt_ha(rest)} ha")
        if cause.get("why"):
            lines.append(f"💡 <b>Why:</b> {e('; '.join(cause['why']))}")
        if cause.get("ai"):
            lines.append(f"🤖 <b>AI second look:</b> {e(_short(cause['ai']))}")
        blocks.append("\n".join(lines))
    else:
        blocks.append("🔎 <b>Most likely:</b> Unclear")

    lines = imagery_lines(imagery)
    if lines:
        blocks.append(lines)
    blocks.append(f"⚠️ <i>Automatic estimate from satellite data ({res_m} m pixels). "
                  "Please verify on the ground.</i>")
    return "\n\n".join(blocks)


def _utc(dt):
    """'20 Dec 12:10 UTC'"""
    return f"{dt.day} {dt:%b} {dt:%H:%M} UTC"


def _age(delta):
    mins = int(delta.total_seconds() // 60)
    if mins < 5:
        return "just now"
    if mins < 60:
        return f"about {mins} minutes ago"
    hours = round(mins / 60)
    if hours < 48:
        return f"about {hours} hour{'' if hours == 1 else 's'} ago"
    days = round(hours / 24)
    return f"about {days} days ago"


def fire_when(span):
    """When the fires were seen and how old the newest is, or None. span: first, last, now (UTC datetimes)."""
    if not span or not span.get("first") or not span.get("last"):
        return None
    a, b, now = span["first"], span["last"], span.get("now")
    if a == b:
        when = _utc(a)
    elif a.date() == b.date():
        when = f"{a.day} {a:%b}, {a:%H:%M} to {b:%H:%M} UTC"
    else:
        when = f"{a.day} {a:%b} {a:%H:%M} to {b.day} {b:%b} {b:%H:%M} UTC"
    text = f"🕒 Detected {when}"
    if now:
        text += f". The newest was {_age(now - b)}"
        if now - a > timedelta(hours=24):
            text += ". Some detections are over a day old: NASA data can arrive late, or this is the first check of this area"
    return text + "."


def fire_alert(name, n_new, places, span=None, hidden=0):
    """places: dicts with lat, lng, frp, last (a datetime) and an optional pa (protected area text)."""
    head = (f"🔥 <b>Fire alert</b>\n<b>{e(name)}</b>\n"
            f"NASA satellites detected {plural(n_new, 'new fire detection', 'new fire detections')} "
            f"at {plural(len(places) + hidden, 'location', 'locations')}.")
    when = fire_when(span)
    blocks = [head + (f"\n{when}" if when else "")]
    for p in places:
        where = f"{p['lat']:.4f}, {p['lng']:.4f}"
        line = (f'📍 <a href="https://www.google.com/maps?q={p["lat"]:.5f},{p["lng"]:.5f}">{where}</a>\n'
                f"Power {p['frp']:.0f} MW")
        if p.get("last"):
            line += f" · latest {_utc(p['last'])}"
        if p.get("pa"):
            line += f"\n🛡 {e(p['pa'])}"
        blocks.append(line)
    if hidden:
        blocks.append(f"…and {plural(hidden, 'more location', 'more locations')}.")
    blocks.append("⚠️ <i>A detection means a satellite saw intense heat in a pixel about 375 m wide. "
                  "It can be a crop fire, a gas flare or a wildfire, so please verify.</i>")
    return "\n\n".join(blocks)
