"""Telegram message layouts. Telegram HTML mode: <b>, <i> and <a href>. Standard library only."""
import re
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


def loss_alert(name, loss_ha, map_link, res_m, cause=None, passes=None, manual=False):
    """The forest loss message. `cause` is the report dict from cause.summarize, or None."""
    if manual:
        head = ["🌳 <b>Forest check</b>", f"<b>{e(name)}</b>",
                "Manual check · not yet confirmed on a second pass"]
    else:
        head = ["🌳 <b>Forest loss alert</b>", f"<b>{e(name)}</b>",
                f"Seen on {passes} recent satellite passes"]
    blocks = ["\n".join(head),
              f"📉 <b>{fmt_ha(loss_ha)} ha</b> of possible forest loss\n"
              f'📍 <a href="{map_link}">Open on map</a>']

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

    blocks.append(f"⚠️ <i>Automatic estimate from satellite data ({res_m} m pixels). "
                  "Please verify on the ground.</i>")
    return "\n\n".join(blocks)


def fire_alert(name, n_new, places, days, hidden=0):
    """places: dicts with lat, lng, frp, last and an optional pa (protected area text)."""
    blocks = [f"🔥 <b>Fire alert</b>\n<b>{e(name)}</b>\n"
              f"NASA satellites detected {plural(n_new, 'new fire detection', 'new fire detections')} "
              f"at {plural(len(places) + hidden, 'location', 'locations')} in the last {days} days."]
    for p in places:
        where = f"{p['lat']:.4f}, {p['lng']:.4f}"
        line = (f'📍 <a href="https://www.google.com/maps?q={p["lat"]:.5f},{p["lng"]:.5f}">{where}</a>\n'
                f"Power {p['frp']:.0f} MW · latest {e(p['last'])} UTC")
        if p.get("pa"):
            line += f"\n🛡 {e(p['pa'])}"
        blocks.append(line)
    if hidden:
        blocks.append(f"…and {plural(hidden, 'more location', 'more locations')}.")
    blocks.append("⚠️ <i>A detection means a satellite saw intense heat in a pixel about 375 m wide. "
                  "It can be a crop fire, a gas flare or a wildfire, so please verify.</i>")
    return "\n\n".join(blocks)

