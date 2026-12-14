"""
Look and feel of the dashboard: the CSS plus small HTML / SVG building blocks.
Everything here returns plain strings, so it has no dependency on Streamlit.
"""
from __future__ import annotations

import html
import itertools
import math

import numpy as np
import pandas as pd

INK = "#0f172a"
MUTED = "#64748b"
LINE = "#e8ebf4"
BLUE = "#1f78b4"
PALETTE = ["#1f78b4", "#f2a900", "#1a9b6c", "#d9638a", "#5aa9e6", "#8e6bd8", "#e8743b"]
TIER_COLORS = {"Entry": "#5aa9e6", "Mid": "#1a9b6c", "Upper": "#f2a900", "Premium": "#d9638a"}

_ids = itertools.count()


def uid(prefix: str = "g") -> str:
    return f"{prefix}{next(_ids)}"


def flat(s: str) -> str:
    """Remove line breaks/indentation so Streamlit's markdown never treats HTML as code."""
    return "".join(line.strip() for line in s.splitlines())


def esc(s) -> str:
    return html.escape(str(s))


# ---------------------------------------------------------------- formatting
D = "&#36;"  # a $ sign that can never be mistaken for LaTeX


def usd(n, short: bool = True) -> str:
    n = float(n)
    a = abs(n)
    if short and a >= 1e6:
        s = f"{a / 1e6:.2f}M"
    elif short and a >= 1e4:
        s = f"{a / 1e3:.0f}K"
    else:
        s = f"{a:,.0f}"
    return ("-" if n < 0 and float(s.replace(",", "").rstrip("MK") or 0) != 0 else "") + D + s


def short_name(s: str, n: int = 22) -> str:
    s = str(s).replace("Bs.As. G.B.A. Zona ", "GBA ").replace("G.B.A. Zona ", "GBA ")
    return s if len(s) <= n else s[: n - 1] + "…"


def delta_html(value: float, label: str = "vs city") -> str:
    """Small coloured change chip such as  ▲ 12%  vs city."""
    if value is None or not np.isfinite(value):
        return ""
    if abs(value) < 0.005:
        return '<b class="d-flat">≈ same</b>'
    cls, arrow = ("d-pos", "▲") if value > 0 else ("d-neg", "▼")
    return f'<b class="{cls}">{arrow} {abs(value):.0%}</b> {label}'


# ------------------------------------------------------------- tiny charts
def spark(values, w: int = 170, h: int = 42, color: str = BLUE, dot: bool = True) -> str:
    v = np.asarray(values, float)
    if len(v) < 2 or not np.isfinite(v).all():
        return ""
    lo, hi = v.min(), v.max()
    span = (hi - lo) or 1.0
    xs = np.linspace(3, w - 7, len(v))
    ys = (h - 5) - (v - lo) / span * (h - 13)
    pts = " L".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    g = uid("sp")
    end = (
        f'<circle cx="{xs[-1]:.1f}" cy="{ys[-1]:.1f}" r="3" fill="#fff" stroke="{color}" stroke-width="1.8"/>'
        if dot else ""
    )
    return (
        f'<svg viewBox="0 0 {w} {h}" class="spark" style="width:100%;height:auto;display:block">'
        f'<defs><linearGradient id="{g}" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0" stop-color="{color}" stop-opacity=".25"/>'
        f'<stop offset="1" stop-color="{color}" stop-opacity="0"/></linearGradient></defs>'
        f'<path d="M{xs[0]:.1f},{h} L{pts} L{xs[-1]:.1f},{h} Z" fill="url(#{g})"/>'
        f'<path d="M{pts}" fill="none" stroke="{color}" stroke-width="1.8" '
        f'stroke-linejoin="round" stroke-linecap="round"/>{end}</svg>'
    )


def density(values: pd.Series, n: int = 44, bw: float = 2.2, rng=None) -> np.ndarray:
    v = pd.Series(values).dropna()
    if rng is None:
        lo, hi = v.quantile([0.01, 0.99])
    else:
        lo, hi = rng
    if hi <= lo:
        hi = lo + 1
    h, _ = np.histogram(v, bins=n, range=(lo, hi))
    k = np.exp(-0.5 * (np.arange(-int(3 * bw), int(3 * bw) + 1) / bw) ** 2)
    return np.convolve(h, k / k.sum(), mode="same").astype(float)


# ------------------------------------------------------------ page chrome
def card(title: str, sub: str = "", body: str = "", right: str = "", cls: str = "", style: str = "") -> str:
    head = ""
    if title or right:
        head = (
            f'<div class="c-h"><div><div class="c-t">{title}</div>'
            f'<div class="c-s">{sub}</div></div><div class="c-r">{right}</div></div>'
        )
    return f'<section class="card {cls}" style="{style}">{head}{body}</section>'


def grid(*children: str, cols: str = "1fr 1fr", gap: int = 14) -> str:
    return f'<div class="grid" style="grid-template-columns:{cols};gap:{gap}px">{"".join(children)}</div>'


def page(*children: str) -> str:
    return flat(f'<div class="bz">{"".join(children)}</div>')


def logo() -> str:
    return flat(
        """
        <div class="logo"><div class="logo-mark">
        <svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
        <path d="M4 20V9l6-4v15"/><path d="M10 20V3l10 5v12"/><path d="M3 20h18"/></svg></div>
        <div><div class="logo-t">BAIRES</div><div class="logo-s">Real estate intelligence</div></div></div>
        """
    )


def empty_state(msg: str) -> str:
    return page(card("Nothing to show", msg, '<div style="height:90px"></div>', cls="glow"))


def kpi_strip(items: list[dict]) -> str:
    cells = "".join(
        f'<div class="kpi"><div class="k-l">{esc(i["label"])}</div><div class="k-v">{i["value"]}</div>'
        f'<div class="k-d">{i["sub"]}</div><div class="k-s">{spark(i.get("spark", []), color=i.get("color", BLUE))}</div></div>'
        for i in items
    )
    return f'<section class="card kpis">{cells}</section>'


def legend(colors: dict) -> str:
    return '<div class="legend">' + "".join(
        f'<span><i style="background:{c}"></i>{esc(short_name(k, 26))}</span>' for k, c in colors.items()
    ) + "</div>"


# ----------------------------------------------------------- orbit chart
def orbit(stats: pd.DataFrame, colors: dict, w: int = 680, h: int = 440) -> str:
    """Neighborhoods as bubbles circling on rings.  Ring = price tier, size = listings."""
    s = stats.sort_values("n", ascending=False).head(60).copy()
    if s.empty:
        return ""
    s = s.sort_values("ppsqm", ascending=False)
    m = len(s)
    s["ring"] = np.minimum((np.arange(m) * 5) // max(m, 1), 4)
    cx, cy = w / 2, h / 2
    radii = [(70, 46), (122, 80), (174, 114), (226, 148), (278, 182)]
    nmax = s["n"].max()
    out = [f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:auto;display:block">']
    out.append(
        "<defs>" + "".join(
            f'<radialGradient id="bub{i}" cx="35%" cy="30%" r="75%"><stop offset="0" stop-color="#fff" stop-opacity=".85"/>'
            f'<stop offset=".45" stop-color="{c}" stop-opacity=".95"/><stop offset="1" stop-color="{c}"/></radialGradient>'
            for i, c in enumerate(PALETTE)
        ) + "</defs>"
    )
    for rx, ry in radii:
        out.append(f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" fill="none" stroke="#cfd6e6" stroke-width="1" opacity=".75"/>')
    out.append(f'<circle cx="{cx}" cy="{cy}" r="3.2" fill="{INK}"/>')

    color_ids = {k: i % len(PALETTE) for i, k in enumerate(colors)}
    labelled = set(s.sort_values("n", ascending=False).head(7).index)
    for ring, grp in s.groupby("ring"):
        rx, ry = radii[int(ring)]
        k = len(grp)
        offset = ring * 0.9 + 0.35
        for j, (name, r) in enumerate(grp.iterrows()):
            ang = 2 * math.pi * (j + 0.5) / k + offset
            x, y = cx + rx * math.cos(ang), cy + ry * math.sin(ang)
            rad = 5 + 13 * math.sqrt(r["n"] / nmax)
            ci = color_ids.get(r["province"], 0)
            out.append(
                f'<g><title>{esc(name)} · {usd(r["ppsqm"])}/m² · {int(r["n"]):,} listings</title>'
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{rad:.1f}" fill="url(#bub{ci})" stroke="#fff" stroke-width="1.5"/></g>'
            )
            if name in labelled:
                left = x + rad + 110 > w
                tx = x - rad - 5 if left else x + rad + 5
                anc = "end" if left else "start"
                out.append(
                    f'<text x="{tx:.1f}" y="{y - 1:.1f}" text-anchor="{anc}" class="o-t">{esc(short_name(name, 20))}</text>'
                    f'<text x="{tx:.1f}" y="{y + 10:.1f}" text-anchor="{anc}" class="o-s">{usd(r["ppsqm"])}/m² · {int(r["n"]):,}</text>'
                )
    out.append("</svg>")
    return "".join(out)


# ------------------------------------------------------ price profile list
def profile_list(items: list[dict]) -> str:
    rows = []
    for it in items:
        rows.append(
            f'<div class="pl-row"><div class="pl-l"><div class="pl-n"><i style="background:{it["color"]}"></i>{esc(short_name(it["name"], 24))}</div>'
            f'<div class="pl-v">{usd(it["median"])}</div><div class="pl-d">{it["delta"]}</div></div>'
            f'<div class="pl-c">{spark(it["curve"], w=240, h=64, color=it["color"], dot=False)}</div></div>'
        )
    return '<div class="pl">' + "".join(rows) + "</div>"


# ------------------------------------------------------------- value map
def value_map(stats: pd.DataFrame, colors: dict, x_med: float, y_med: float, w: int = 1000, h: int = 330) -> str:
    s = stats.copy()
    ml, mr, mt, mb = 62, 22, 34, 40
    xmax = max(s["size"].max(), x_med) * 1.08
    xmin = max(0.0, min(s["size"].min(), x_med) * 0.9)
    ymax = s["ppsqm"].max() * 1.08
    ymin = max(0.0, s["ppsqm"].min() * 0.85)
    px = lambda v: ml + (v - xmin) / (xmax - xmin) * (w - ml - mr)
    py = lambda v: h - mb - (v - ymin) / (ymax - ymin) * (h - mt - mb)
    nmax = s["n"].max()
    out = [f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:auto;display:block">']
    for i in range(5):
        v = ymin + (ymax - ymin) * i / 4
        out.append(f'<line x1="{ml}" x2="{w - mr}" y1="{py(v):.1f}" y2="{py(v):.1f}" stroke="#e8ebf4"/>')
        out.append(f'<text x="{ml - 8}" y="{py(v) + 3:.1f}" text-anchor="end" class="ax">{usd(v)}</text>')
        xv = xmin + (xmax - xmin) * i / 4
        out.append(f'<text x="{px(xv):.1f}" y="{h - mb + 18}" text-anchor="middle" class="ax">{xv:.0f} m²</text>')
    X, Y = px(x_med), py(y_med)
    out.append(f'<line x1="{X:.1f}" x2="{X:.1f}" y1="{mt}" y2="{h - mb}" stroke="#aab3c8" stroke-dasharray="4 4"/>')
    out.append(f'<line x1="{ml}" x2="{w - mr}" y1="{Y:.1f}" y2="{Y:.1f}" stroke="#aab3c8" stroke-dasharray="4 4"/>')
    for txt, x, y, a in [
        ("SMALL · PRICEY", ml + 6, mt - 14, "start"), ("LARGE · PRICEY", w - mr - 4, mt - 14, "end"),
        ("SMALL · AFFORDABLE", ml + 6, h - mb - 8, "start"), ("LARGE · AFFORDABLE", w - mr - 4, h - mb - 8, "end"),
    ]:
        out.append(f'<text x="{x}" y="{y}" text-anchor="{a}" class="quad">{txt}</text>')
    color_ids = {k: i % len(PALETTE) for i, k in enumerate(colors)}
    s = s.sort_values("n", ascending=False)
    labelled = set(s.head(4).index) | set(s.nlargest(3, "ppsqm").index) | set(s.nsmallest(2, "ppsqm").index)
    for name, r in s.iterrows():
        rad = 4 + 11 * math.sqrt(r["n"] / nmax)
        c = PALETTE[color_ids.get(r["province"], 0)]
        out.append(
            f'<g><title>{esc(name)} · {usd(r["ppsqm"])}/m² · {r["size"]:.0f} m² · {int(r["n"]):,} listings</title>'
            f'<circle cx="{px(r["size"]):.1f}" cy="{py(r["ppsqm"]):.1f}" r="{rad:.1f}" fill="{c}" fill-opacity=".78" stroke="#fff" stroke-width="1.5"/></g>'
        )
        if name in labelled:
            out.append(f'<text x="{px(r["size"]) + rad + 4:.1f}" y="{py(r["ppsqm"]) + 3:.1f}" class="o-t">{esc(short_name(name, 18))}</text>')
    out.append("</svg>")
    return "".join(out)


def quad_tiles(tiles: list[dict]) -> str:
    return '<div class="tiles">' + "".join(
        f'<div class="tile" style="--c:{t["color"]}"><div class="tile-t">{esc(t["name"])}</div>'
        f'<div class="tile-v">{t["count"]} <span>neighborhoods</span></div>'
        f'<div class="tile-s">{t["share"]:.0%} of listings · median {usd(t["ppsqm"])}/m²</div>'
        f'<div class="tile-bar"><i style="width:{max(t["share"] * 100, 2):.0f}%"></i></div></div>'
        for t in tiles
    ) + "</div>"


# ---------------------------------------------------------- ladder + table
def range_bars(rows: list[dict], vmax: float, city_med: float) -> str:
    out = []
    for r in rows:
        left = r["p25"] / vmax * 100
        width = max((r["p75"] - r["p25"]) / vmax * 100, 1.5)
        med = r["med"] / vmax * 100
        d = (r["med"] / city_med - 1) if city_med else 0
        out.append(
            f'<div class="rb"><div class="rb-n">{esc(short_name(r["name"], 20))}</div>'
            f'<div class="rb-t"><div class="rb-bar" style="left:{left:.1f}%;width:{width:.1f}%;background:{r["color"]}"></div>'
            f'<div class="rb-tick" style="left:{med:.1f}%"></div></div>'
            f'<div class="rb-v">{usd(r["med"])}<span>{delta_html(d, "")}</span></div></div>'
        )
    return '<div class="rbs">' + "".join(out) + "</div>"


def rank_table(rows: list[dict]) -> str:
    head = '<div class="rt-h"><span>#</span><span>Neighborhood</span><span>Median price</span><span>Listings share</span><span>Price / m²</span><span>Size</span></div>'
    body = []
    for i, r in enumerate(rows, 1):
        body.append(
            f'<div class="rt-r"><span class="rt-i">{i}</span>'
            f'<span class="rt-n"><i style="background:{r["color"]}"></i>{esc(short_name(r["name"], 22))}</span>'
            f'<span>{usd(r["price"])}</span>'
            f'<span class="rt-s"><em><i style="width:{max(r["share"] / r["share_max"] * 100, 3):.0f}%"></i></em>{r["share"]:.1%}</span>'
            f'<span>{usd(r["ppsqm"])} <small>{delta_html(r["delta"], "")}</small></span>'
            f'<span>{r["size"]:.0f} m²</span></div>'
        )
    return f'<div class="rt">{head}{"".join(body)}</div>'


# ----------------------------------------------------------------- sankey
def sankey(prov: pd.Series, tier: pd.Series, size: pd.Series, prov_colors: dict, w: int = 1000, h: int = 320) -> str:
    top = 12
    pad = 9
    node_w = 11
    x0, x1, x2 = 190, w / 2 - node_w / 2, w - 200
    total = len(prov)

    p_order = prov.value_counts().index.tolist()
    s_order = list(size.cat.categories) if hasattr(size, "cat") else sorted(size.unique())
    k_max = max(len(p_order), len(TIER_COLORS), len(s_order))
    scale = (h - 2 * top - pad * (k_max - 1)) / total

    def nodes_for(series: pd.Series, order: list) -> dict:
        counts = series.value_counts()
        order = [o for o in order if o in counts.index]
        used = counts[order].sum() * scale + pad * (len(order) - 1)
        y, nodes = top + (h - 2 * top - used) / 2, {}
        for o in order:
            ht = counts[o] * scale
            nodes[o] = {"y": y, "h": ht, "in": 0.0, "out": 0.0, "n": int(counts[o])}
            y += ht + pad
        return nodes

    n_prov = nodes_for(prov, p_order)
    n_tier = nodes_for(tier, list(TIER_COLORS))
    n_size = nodes_for(size, s_order)
    # make the middle/right columns use the same vertical scale
    out = [f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:auto;display:block">']

    def band(a, b, ax, bx, cnt, color, tip):
        ht = cnt * scale
        ya, yb = a["y"] + a["out"], b["y"] + b["in"]
        a["out"] += ht
        b["in"] += ht
        xm = (ax + bx) / 2
        d = (f"M{ax},{ya:.1f} C{xm},{ya:.1f} {xm},{yb:.1f} {bx},{yb:.1f} "
             f"L{bx},{yb + ht:.1f} C{xm},{yb + ht:.1f} {xm},{ya + ht:.1f} {ax},{ya + ht:.1f} Z")
        out.append(f'<path d="{d}" fill="{color}" fill-opacity=".30" class="band"><title>{tip}</title></path>')

    ct1 = pd.crosstab(prov, tier)
    for p in n_prov:
        for t in n_tier:
            c = int(ct1.loc[p, t]) if (p in ct1.index and t in ct1.columns) else 0
            if c:
                band(n_prov[p], n_tier[t], x0 + node_w, x1, c, prov_colors.get(p, "#94a3b8"), f"{esc(p)} → {t}: {c:,}")
    ct2 = pd.crosstab(tier, size)
    for t in n_tier:
        for s_ in n_size:
            c = int(ct2.loc[t, s_]) if (t in ct2.index and s_ in ct2.columns) else 0
            if c:
                band(n_tier[t], n_size[s_], x1 + node_w, x2, c, TIER_COLORS[t], f"{t} → {esc(s_)}: {c:,}")

    for nodes, x, side, col in [(n_prov, x0, "left", None), (n_tier, x1, "mid", "tier"), (n_size, x2, "right", None)]:
        for name, nd in nodes.items():
            c = TIER_COLORS.get(name, prov_colors.get(name, "#64748b")) if col == "tier" or side == "left" else "#64748b"
            out.append(f'<rect x="{x}" y="{nd["y"]:.1f}" width="{node_w}" height="{max(nd["h"], 1.5):.1f}" rx="3" fill="{c}"/>')
            share = nd["n"] / total
            cy = nd["y"] + nd["h"] / 2
            if side == "left":
                tx, anchor = x - 8, "end"
            else:
                tx, anchor = x + node_w + 8, "start"
            out.append(f'<text x="{tx}" y="{cy - 1:.1f}" text-anchor="{anchor}" class="sk-t">{esc(short_name(name, 24))}</text>')
            out.append(f'<text x="{tx}" y="{cy + 11:.1f}" text-anchor="{anchor}" class="sk-s">{share:.0%} · {nd["n"]:,}</text>')
    out.append("</svg>")
    return "".join(out)


def sankey_headers(w_label=("LOCATION", "PRICE TIER", "SIZE")) -> str:
    return f'<div class="sk-h"><span>{w_label[0]}</span><span>{w_label[1]}</span><span>{w_label[2]}</span></div>'


# ------------------------------------------------------------------ map
def geo_scatter(df: pd.DataFrame, w: int = 560, h: int = 400) -> tuple[str, float, float]:
    s = df.sample(min(len(df), 2200), random_state=3)
    lat0 = s["lat"].median()
    x = s["lon"] * math.cos(math.radians(lat0))
    y = -s["lat"]
    xl, xh = x.quantile([0.005, 0.995])
    yl, yh = y.quantile([0.005, 0.995])
    keep = x.between(xl, xh) & y.between(yl, yh)
    s, x, y = s[keep], x[keep], y[keep]
    pad = 14
    sc = min((w - 2 * pad) / max(xh - xl, 1e-9), (h - 2 * pad) / max(yh - yl, 1e-9))
    ox = (w - (xh - xl) * sc) / 2
    oy = (h - (yh - yl) * sc) / 2
    lo, hi = s["price_per_sqm"].quantile([0.05, 0.95])
    t = ((s["price_per_sqm"] - lo) / max(hi - lo, 1e-9)).clip(0, 1)
    stops = [(0, (90, 169, 230)), (0.5, (142, 107, 216)), (1, (242, 169, 0))]

    def col(v):
        for (a, ca), (b, cb) in zip(stops, stops[1:]):
            if v <= b:
                f = (v - a) / (b - a)
                return "#%02x%02x%02x" % tuple(int(ca[i] + (cb[i] - ca[i]) * f) for i in range(3))
        return "#f2a900"

    dots = "".join(
        f'<circle cx="{ox + (xi - xl) * sc:.0f}" cy="{oy + (yi - yl) * sc:.0f}" r="2.3" fill="{col(round(ti * 12) / 12)}"/>'
        for xi, yi, ti in zip(x.to_numpy(), y.to_numpy(), t.to_numpy())
    )
    svg = (f'<svg class="geo" viewBox="0 0 {w} {h}" style="width:100%;height:auto;display:block"><rect width="{w}" height="{h}" rx="14" fill="#f8f9fd"/>'
           f'<g fill-opacity=".55">{dots}</g></svg>')
    return svg, float(lo), float(hi)


def gradient_legend(lo: float, hi: float) -> str:
    return (
        f'<div class="gl"><span>{usd(lo)}/m²</span><i></i><span>{usd(hi)}/m²</span></div>'
    )


def tier_mix(rows: list[dict]) -> str:
    out = []
    for r in rows:
        segs = "".join(
            f'<div class="tm-s" style="width:{v * 100:.1f}%;background:{TIER_COLORS[k]}" title="{k}: {v:.0%}">{f"{v:.0%}" if v > 0.09 else ""}</div>'
            for k, v in r["mix"].items() if v > 0
        )
        out.append(f'<div class="tm"><div class="tm-n">{esc(short_name(r["name"], 22))}<span>{r["n"]:,}</span></div><div class="tm-b">{segs}</div></div>')
    leg = '<div class="legend">' + "".join(f'<span><i style="background:{c}"></i>{k}</span>' for k, c in TIER_COLORS.items()) + "</div>"
    return "".join(out) + leg


# ------------------------------------------------------------- model bits
def compare_bars(metrics: pd.DataFrame, best: str) -> str:
    vmax = metrics["Test RMSE"].max()
    out = []
    for name, r in metrics.iterrows():
        c = "#1a9b6c" if name == best else ("#cbd5e1" if name == "Baseline" else "#5aa9e6")
        out.append(
            f'<div class="cb"><div class="cb-n">{name}{" <em>best</em>" if name == best else ""}</div>'
            f'<div class="cb-t"><i style="width:{r["Test RMSE"] / vmax * 100:.0f}%;background:{c}"></i></div>'
            f'<div class="cb-v">{usd(r["Test RMSE"])}<span>R² {r["Test R2"]:.2f}</span></div></div>'
        )
    return '<div class="cbs">' + "".join(out) + "</div>"


def pred_vs_actual(y, p, mae: float, w: int = 520, h: int = 330) -> str:
    y, p = np.asarray(y, float), np.asarray(p, float)
    idx = np.random.default_rng(2).choice(len(y), size=min(len(y), 700), replace=False)
    y, p = y[idx], p[idx]
    ml, mb, mt, mr = 56, 34, 12, 14
    top = max(y.max(), p.max()) * 1.04
    px = lambda v: ml + v / top * (w - ml - mr)
    py = lambda v: h - mb - v / top * (h - mb - mt)
    out = [f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:auto;display:block">']
    for i in range(5):
        v = top * i / 4
        out.append(f'<line x1="{ml}" x2="{w - mr}" y1="{py(v):.1f}" y2="{py(v):.1f}" stroke="#e8ebf4"/>')
        out.append(f'<text x="{ml - 8}" y="{py(v) + 3:.1f}" text-anchor="end" class="ax">{usd(v)}</text>')
        out.append(f'<text x="{px(v):.1f}" y="{h - mb + 16}" text-anchor="middle" class="ax">{usd(v)}</text>')
    band = (f'M{px(0):.1f},{py(mae):.1f} L{px(top):.1f},{py(top + mae):.1f} '
            f'L{px(top):.1f},{py(max(top - mae, 0)):.1f} L{px(mae):.1f},{py(0):.1f} L{px(0):.1f},{py(0):.1f} Z')
    out.append(f'<path d="{band}" fill="#1f78b4" fill-opacity=".07"/>')
    out.append(f'<line x1="{px(0):.1f}" y1="{py(0):.1f}" x2="{px(top):.1f}" y2="{py(top):.1f}" stroke="#d9638a" stroke-width="1.6" stroke-dasharray="5 4"/>')
    for a, b in zip(y, p):
        out.append(f'<circle cx="{px(a):.1f}" cy="{py(max(b, 0)):.1f}" r="2.6" fill="#1f78b4" fill-opacity=".38"/>')
    out.append("</svg>")
    return "".join(out)


def drivers(coefs: pd.Series, n: int = 10) -> str:
    nice = {"surface_covered_in_m2": "Surface covered (m²)", "lat": "Latitude", "lon": "Longitude"}

    def label(k: str) -> str:
        for pre in ("neighborhood_", "province_", "property_type_"):
            if k.startswith(pre):
                return k[len(pre):]
        return nice.get(k, k)

    top = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(n)
    vmax = top.abs().max() or 1
    rows = []
    for k, v in top.items():
        wpc = abs(v) / vmax * 50
        bar = (f'<i class="pos" style="left:50%;width:{wpc:.1f}%"></i>' if v >= 0
               else f'<i class="neg" style="right:50%;width:{wpc:.1f}%"></i>')
        rows.append(
            f'<div class="dr"><div class="dr-n">{esc(short_name(label(k), 24))}</div>'
            f'<div class="dr-t"><u></u>{bar}</div><div class="dr-v">{"+" if v >= 0 else "−"}{usd(abs(v))}</div></div>'
        )
    return '<div class="drs">' + "".join(rows) + "</div>"


def resid_hist(resid, w: int = 520, h: int = 300) -> str:
    r = np.asarray(resid, float)
    lo, hi = np.quantile(r, [0.01, 0.99])
    hist, edges = np.histogram(r, bins=36, range=(lo, hi))
    ml, mb, mt, mr = 14, 34, 16, 14
    bw = (w - ml - mr) / len(hist)
    top = hist.max() or 1
    px = lambda v: ml + (v - lo) / (hi - lo) * (w - ml - mr)
    out = [f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:auto;display:block">']
    for i, c in enumerate(hist):
        bh = c / top * (h - mb - mt)
        mid = (edges[i] + edges[i + 1]) / 2
        out.append(f'<rect x="{ml + i * bw + 1:.1f}" y="{h - mb - bh:.1f}" width="{bw - 2:.1f}" height="{bh:.1f}" rx="3" fill="{"#1a9b6c" if abs(mid) < (hi - lo) * 0.15 else "#5aa9e6"}" fill-opacity=".8"/>')
    out.append(f'<line x1="{px(0):.1f}" x2="{px(0):.1f}" y1="{mt}" y2="{h - mb}" stroke="#d9638a" stroke-width="1.6" stroke-dasharray="5 4"/>')
    for v in np.linspace(lo, hi, 5):
        out.append(f'<text x="{px(v):.1f}" y="{h - mb + 16}" text-anchor="middle" class="ax">{"-" if v < 0 else ""}{usd(abs(v))}</text>')
    out.append("</svg>")
    return "".join(out)


# --------------------------------------------------------- predictor bits
def size_curve(points: list, current: float, w: int = 640, h: int = 250) -> str:
    """points = [(m2, estimated price), ...]"""
    xs = np.array([p[0] for p in points], float)
    ys = np.array([p[1] for p in points], float)
    ml, mr, mt, mb = 56, 18, 14, 32
    px = lambda v: ml + (v - xs.min()) / max(xs.max() - xs.min(), 1e-9) * (w - ml - mr)
    top = ys.max() * 1.08
    py = lambda v: h - mb - v / top * (h - mb - mt)
    g = uid("sc")
    pts = " L".join(f"{px(x):.1f},{py(y):.1f}" for x, y in zip(xs, ys))
    out = [f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:auto;display:block"><defs>'
           f'<linearGradient id="{g}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#7c5cff" stop-opacity=".25"/>'
           f'<stop offset="1" stop-color="#7c5cff" stop-opacity="0"/></linearGradient></defs>']
    for i in range(5):
        v = top * i / 4
        out.append(f'<line x1="{ml}" x2="{w - mr}" y1="{py(v):.1f}" y2="{py(v):.1f}" stroke="#e8ebf4"/>')
        out.append(f'<text x="{ml - 8}" y="{py(v) + 3:.1f}" text-anchor="end" class="ax">{usd(v)}</text>')
    for x in np.linspace(xs.min(), xs.max(), 6):
        out.append(f'<text x="{px(x):.1f}" y="{h - mb + 18}" text-anchor="middle" class="ax">{x:.0f} m²</text>')
    out.append(f'<path d="M{px(xs[0]):.1f},{py(0):.1f} L{pts} L{px(xs[-1]):.1f},{py(0):.1f} Z" fill="url(#{g})"/>')
    out.append(f'<path d="M{pts}" fill="none" stroke="#7c5cff" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round"/>')
    cur = float(np.interp(current, xs, ys))
    out.append(f'<line x1="{px(current):.1f}" x2="{px(current):.1f}" y1="{mt}" y2="{h - mb}" stroke="#aab3c8" stroke-dasharray="4 4"/>')
    out.append(f'<circle cx="{px(current):.1f}" cy="{py(cur):.1f}" r="6" fill="#fff" stroke="#7c5cff" stroke-width="3"/>')
    out.append("</svg>")
    return "".join(out)


def simple_bars(rows: list[dict]) -> str:
    """rows: name, value, color, highlight"""
    vmax = max(r["value"] for r in rows) or 1
    out = []
    for r in rows:
        weight = "800" if r.get("highlight") else "600"
        out.append(
            f'<div class="cb"><div class="cb-n" style="font-weight:{weight}">{esc(short_name(r["name"], 16))}</div>'
            f'<div class="cb-t"><i style="width:{r["value"] / vmax * 100:.0f}%;background:{r["color"]}"></i></div>'
            f'<div class="cb-v">{usd(r["value"])}</div></div>'
        )
    return '<div class="cbs" style="gap:11px">' + "".join(out) + "</div>"


def estimate_card(est: float, mae: float, p25: float, med: float, p75: float, hood: str, surface: float) -> str:
    low, high = max(est - mae, 0), est + mae
    lo = min(low, p25) * 0.85
    hi = max(high, p75) * 1.08
    pos = lambda v: (v - lo) / (hi - lo) * 100
    scale = "".join(
        f'<span style="left:{pos(lo + (hi - lo) * i / 4):.0f}%">{usd(lo + (hi - lo) * i / 4)}</span>' for i in range(5)
    )
    body = (
        f'<div class="est"><div class="est-v">{usd(est, short=False)}</div>'
        f'<div class="est-s">Estimated asking price · {surface:.0f} m² in {esc(hood)}</div>'
        f'<div class="est-r"><div class="est-track">'
        f'<div class="est-band" style="left:{pos(p25):.1f}%;width:{pos(p75) - pos(p25):.1f}%"></div>'
        f'<div class="est-err" style="left:{pos(low):.1f}%;width:{pos(high) - pos(low):.1f}%"></div>'
        f'<div class="est-mark" style="left:{pos(est):.1f}%"></div>'
        f'<div class="est-med" style="left:{pos(med):.1f}%"></div></div>'
        f'<div class="est-scale">{scale}</div></div>'
        f'<div class="est-key"><span><i style="background:#1f78b4"></i>Likely range ({usd(low)} – {usd(high)})</span>'
        f'<span><i style="background:#cbd5e1"></i>Middle half of {esc(short_name(hood, 24))} listings</span>'
        f'<span><i style="background:{INK};width:3px"></i>Neighborhood median</span></div></div>'
    )
    return card("Price estimate", "From the best-performing model", body, cls="glow")


def mini_stat(label: str, value: str, sub: str = "") -> str:
    return f'<section class="card mini"><div class="k-l">{esc(label)}</div><div class="k-v sm">{value}</div><div class="k-d">{sub}</div></section>'


# ------------------------------------------------------------------ chat
def chat_html(messages: list[tuple[str, str]], n_rows: int, n_hoods: int, n_prov: int) -> str:
    head = (
        f'<div class="ap-h"><div class="ap-orb"></div><div><div class="c-t">Ask the data</div>'
        f'<div class="c-s">Reading {n_rows:,} listings</div><div class="c-s">{n_prov} provinces · {n_hoods} neighborhoods</div></div></div>'
    )
    greet = (
        '<div class="msg a"><i class="dot"></i><div>Hi! Ask me anything about these listings: prices, '
        'neighborhoods, sizes or the price model.</div></div>'
    )
    body = ""
    for q, a in messages:
        body += f'<div class="msg q">{esc(q)}</div><div class="msg a"><i class="dot"></i><div>{a}</div></div>'
    return flat(f'<div class="ap">{head}{greet}{body}</div>')


# ------------------------------------------------------------------- CSS
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root{--ink:#0f172a;--muted:#64748b;--line:#e8ebf4;--blue:#1f78b4}
html,body,.stApp,[class*="css"]{font-family:'Inter',system-ui,-apple-system,'Segoe UI',Roboto,sans-serif}
.stApp{background:
 radial-gradient(1100px 560px at 6% -8%,#e8e3ff 0%,rgba(232,227,255,0) 62%),
 radial-gradient(900px 520px at 98% 2%,#ffe8d4 0%,rgba(255,232,212,0) 58%),
 radial-gradient(1000px 700px at 55% 112%,#dcefff 0%,rgba(220,239,255,0) 62%),#f5f6fb;color:var(--ink)}
header[data-testid="stHeader"]{background:transparent}
#MainMenu,footer,[data-testid="stToolbar"],[data-testid="stDecoration"]{visibility:hidden;height:0}
.block-container{padding:1rem 1.6rem 2.5rem;max-width:1600px}

/* header controls */
.logo{display:flex;align-items:center;gap:11px;padding:4px 6px}
.logo-mark{width:42px;height:42px;border-radius:13px;display:flex;align-items:center;justify-content:center;
 background:linear-gradient(135deg,#3b82f6,#7c5cff 60%,#c06cf0);box-shadow:0 8px 18px -6px rgba(99,102,241,.55)}
.logo-t{font-weight:800;letter-spacing:.04em;font-size:1.05rem;line-height:1.05}
.logo-s{font-size:.66rem;color:var(--muted);margin-top:2px}
div[data-testid="stSelectbox"] label p,div[data-testid="stNumberInput"] label p,div[data-testid="stSlider"] label p,
div[data-testid="stTextInput"] label p{font-size:.66rem;font-weight:600;color:var(--muted);letter-spacing:.02em}
div[data-baseweb="select"]>div{background:rgba(255,255,255,.92);border:1px solid var(--line);border-radius:11px;min-height:38px;font-size:.78rem;
 box-shadow:0 1px 2px rgba(15,23,42,.04)}
div[data-testid="stSegmentedControl"] button,div[data-testid="stButtonGroup"] button{font-size:.8rem;font-weight:600}
div[data-testid="stSegmentedControl"],div[data-testid="stButtonGroup"]{background:rgba(255,255,255,.9);border-radius:14px;padding:3px;border:1px solid var(--line);
 box-shadow:0 1px 2px rgba(15,23,42,.04);width:fit-content}
div[data-testid="stSegmentedControl"] button,div[data-testid="stButtonGroup"] button{border-radius:11px;border:0}

/* cards */
.bz{display:flex;flex-direction:column;gap:14px}
.grid{display:grid}
.card{position:relative;background:rgba(255,255,255,.80);border:1px solid rgba(255,255,255,.95);border-radius:20px;
 box-shadow:0 1px 2px rgba(15,23,42,.04),0 16px 34px -14px rgba(76,81,140,.22);padding:18px 20px;overflow:hidden;min-width:0}
.card>*{position:relative}
.card.glow::before{content:"";position:absolute;inset:0;pointer-events:none;
 background:radial-gradient(420px 280px at 62% 52%,rgba(168,140,255,.22),transparent 70%),
 radial-gradient(380px 260px at 38% 74%,rgba(255,190,130,.24),transparent 70%),
 radial-gradient(300px 200px at 85% 20%,rgba(120,190,255,.16),transparent 70%)}
.c-h{display:flex;justify-content:space-between;align-items:flex-start;gap:12px;margin-bottom:10px}
.c-t{font-size:.9rem;font-weight:700;color:var(--ink)}
.c-s{font-size:.68rem;color:var(--muted);margin-top:2px;line-height:1.35}
.c-r{text-align:right;white-space:nowrap}.c-r b{font-size:1.25rem;font-weight:800;display:block;letter-spacing:-.01em}.c-r span{font-size:.62rem;color:var(--muted)}

/* kpis */
.card.kpis{padding:0;display:grid;grid-template-columns:repeat(5,1fr)}
.kpi{padding:18px 22px 10px;border-right:1px solid var(--line);min-width:0}.kpi:last-child{border-right:0}
.k-l{font-size:.62rem;letter-spacing:.09em;color:var(--muted);font-weight:700;text-transform:uppercase}
.k-v{font-size:2rem;font-weight:700;letter-spacing:-.025em;margin:6px 0 3px;line-height:1.05}
.k-v.sm{font-size:1.55rem}
.k-d{font-size:.67rem;color:var(--muted);min-height:1em}
.k-s{margin-top:6px}
b.d-pos{color:#1f78b4}b.d-neg{color:#d9638a}b.d-flat{color:var(--muted)}

/* legend */
.legend{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:.66rem;color:#475569;margin-top:10px}
.legend i{display:inline-block;width:9px;height:9px;border-radius:3px;margin-right:6px;vertical-align:-1px}
.o-t{font-size:10.5px;font-weight:700;fill:#0f172a;paint-order:stroke;stroke:#fff;stroke-width:3px}
.o-s{font-size:9px;fill:#64748b;paint-order:stroke;stroke:#fff;stroke-width:3px}
.ax{font-size:10px;fill:#94a3b8}.quad{font-size:9px;font-weight:700;letter-spacing:.08em;fill:#94a3b8}

/* profile list */
.pl{display:flex;flex-direction:column}
.pl-row{display:grid;grid-template-columns:128px 1fr;gap:10px;align-items:center;padding:9px 0;border-bottom:1px solid #eef0f7}.pl-row:last-child{border:0}
.pl-n{font-size:.68rem;font-weight:700;display:flex;align-items:center;gap:7px}.pl-n i{width:9px;height:9px;border-radius:3px;flex:none}
.pl-v{font-size:1.35rem;font-weight:700;letter-spacing:-.02em;margin-top:3px}.pl-d{font-size:.62rem;color:var(--muted)}

/* value-map tiles */
.tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-top:6px}
.tile{border-top:3px solid var(--c);padding:10px 4px 0}.tile-t{font-size:.6rem;font-weight:700;letter-spacing:.08em;color:var(--muted)}
.tile-v{font-size:1.5rem;font-weight:700;margin-top:3px}.tile-v span{font-size:.7rem;font-weight:500;color:var(--muted)}
.tile-s{font-size:.64rem;color:var(--muted);margin-top:2px}
.tile-bar{height:3px;background:#eef0f7;border-radius:3px;margin-top:8px;overflow:hidden}.tile-bar i{display:block;height:100%;background:var(--c)}

/* range bars */
.rbs{display:flex;flex-direction:column;gap:11px;margin-top:4px}
.rb{display:grid;grid-template-columns:120px 1fr 108px;gap:10px;align-items:center}
.rb-n{font-size:.72rem;font-weight:600;color:#334155;text-align:right;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.rb-t{position:relative;height:16px;background:#f0f2f9;border-radius:9px}
.rb-bar{position:absolute;top:0;bottom:0;border-radius:9px;opacity:.88}
.rb-tick{position:absolute;top:-3px;bottom:-3px;width:3px;background:#0f172a;border-radius:2px}
.rb-v{font-size:.78rem;font-weight:700}.rb-v span{display:block;font-size:.6rem;font-weight:600}

/* rank table */
.rt{font-size:.74rem}
.rt-h,.rt-r{display:grid;grid-template-columns:26px 1.5fr .9fr 1.3fr 1.2fr .7fr;gap:8px;align-items:center;padding:8px 4px}
.rt-h{font-size:.6rem;letter-spacing:.06em;font-weight:700;color:var(--muted);text-transform:uppercase;border-bottom:1px solid var(--line)}
.rt-r{border-bottom:1px solid #f0f2f9}.rt-r:last-child{border:0}
.rt-i{color:var(--muted);font-weight:600}.rt-n{font-weight:600;display:flex;align-items:center;gap:7px;white-space:nowrap;overflow:hidden}
.rt-n i{width:8px;height:8px;border-radius:50%;flex:none}
.rt-s{display:flex;align-items:center;gap:8px;color:#475569}.rt-s em{flex:1;height:6px;background:#eef0f7;border-radius:4px;overflow:hidden;display:block}
.rt-s em i{display:block;height:100%;background:linear-gradient(90deg,#1f78b4,#5aa9e6);border-radius:4px}
.rt small{font-size:.6rem;font-weight:600}

/* sankey + map + mix */
.sk-t{font-size:11px;font-weight:700;fill:#0f172a;paint-order:stroke;stroke:#fff;stroke-width:3px}
.sk-s{font-size:9.5px;fill:#64748b;paint-order:stroke;stroke:#fff;stroke-width:3px}
.band{transition:fill-opacity .15s}.band:hover{fill-opacity:.55}
.sk-h{display:flex;justify-content:space-between;font-size:.58rem;font-weight:700;letter-spacing:.1em;color:#94a3b8;padding:0 6px 2px}
.gl{display:flex;align-items:center;gap:10px;font-size:.64rem;color:var(--muted);margin-top:10px}
.gl i{flex:1;height:8px;border-radius:6px;background:linear-gradient(90deg,#5aa9e6,#8e6bd8,#f2a900)}
.tm{margin-bottom:12px}.tm-n{font-size:.72rem;font-weight:600;display:flex;justify-content:space-between;margin-bottom:5px}.tm-n span{color:var(--muted);font-weight:500}
.tm-b{display:flex;height:26px;border-radius:9px;overflow:hidden}.tm-s{display:flex;align-items:center;justify-content:center;font-size:.62rem;font-weight:700;color:#fff}

/* model */
.cbs{display:flex;flex-direction:column;gap:16px;margin-top:10px}
.cb{display:grid;grid-template-columns:92px 1fr 100px;gap:12px;align-items:center}
.cb-n{font-size:.78rem;font-weight:700}.cb-n em{font-style:normal;font-size:.55rem;background:#dcfce7;color:#15803d;padding:2px 6px;border-radius:8px;margin-left:4px;vertical-align:1px}
.cb-t{height:20px;background:#f0f2f9;border-radius:10px;overflow:hidden}.cb-t i{display:block;height:100%;border-radius:10px}
.cb-v{font-size:.82rem;font-weight:700}.cb-v span{display:block;font-size:.62rem;color:var(--muted);font-weight:500}
.drs{display:flex;flex-direction:column;gap:9px;margin-top:6px}
.dr{display:grid;grid-template-columns:130px 1fr 84px;gap:10px;align-items:center}
.dr-n{font-size:.72rem;font-weight:600;text-align:right;color:#334155;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.dr-t{position:relative;height:14px}.dr-t u{position:absolute;left:50%;top:-2px;bottom:-2px;width:1px;background:#cbd5e1}
.dr-t i{position:absolute;top:1px;bottom:1px;border-radius:7px}.dr-t i.pos{background:linear-gradient(90deg,#34d399,#1a9b6c)}.dr-t i.neg{background:linear-gradient(270deg,#f08aa9,#d9638a)}
.dr-v{font-size:.74rem;font-weight:700}

/* predictor */
.est{padding:6px 0 4px}.est-v{font-size:3.6rem;font-weight:800;letter-spacing:-.04em;line-height:1;
 background:linear-gradient(90deg,#1f78b4,#7c5cff 60%,#d9638a);-webkit-background-clip:text;background-clip:text;color:transparent}
.est-s{font-size:.78rem;color:var(--muted);margin:8px 0 26px}
.est-track{position:relative;height:22px;background:#eef0f7;border-radius:12px}
.est-band{position:absolute;top:0;bottom:0;background:#cbd5e1;border-radius:12px;opacity:.85}
.est-err{position:absolute;top:5px;bottom:5px;background:linear-gradient(90deg,#1f78b4,#7c5cff);border-radius:8px;opacity:.92}
.est-mark{position:absolute;top:-6px;bottom:-6px;width:5px;margin-left:-2px;background:#fff;border:2px solid #1f78b4;border-radius:4px;box-shadow:0 2px 6px rgba(31,120,180,.4)}
.est-med{position:absolute;top:-4px;bottom:-4px;width:3px;margin-left:-1px;background:#0f172a;border-radius:2px}
.est-scale{position:relative;height:18px;margin-top:8px}.est-scale span{position:absolute;transform:translateX(-50%);font-size:.62rem;color:#94a3b8}
.est-key{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:.68rem;color:#475569;margin-top:14px}
.est-key i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px;vertical-align:-1px}
.card.mini{padding:16px 18px}

/* ask panel */
.st-key-askpanel,.st-key-inputpanel{background:rgba(255,255,255,.82);border:1px solid rgba(255,255,255,.95)!important;border-radius:20px!important;
 box-shadow:0 1px 2px rgba(15,23,42,.04),0 16px 34px -14px rgba(76,81,140,.22);padding:6px 8px}
.ap-h{display:flex;gap:12px;align-items:center;padding:8px 6px 12px;border-bottom:1px solid var(--line);margin-bottom:12px}
.ap-orb{width:34px;height:34px;border-radius:50%;flex:none;background:radial-gradient(circle at 30% 28%,#fff,#c7b8ff 45%,#8fb9ff 100%);box-shadow:0 4px 14px -4px rgba(124,92,255,.6)}
.msg{font-size:.74rem;line-height:1.5;color:#1e293b;margin-bottom:12px}
.msg.a{display:flex;gap:9px;align-items:flex-start}.msg.a .dot{width:10px;height:10px;border-radius:50%;background:#c7d2fe;flex:none;margin-top:5px}
.msg.q{background:#eef0f7;border-radius:14px;padding:7px 12px;margin-left:auto;width:fit-content;max-width:90%;font-size:.72rem}
.msg ul{margin:6px 0 0 16px;padding:0}.msg li{margin-bottom:3px}
.st-key-askpanel .stButton button{display:flex;justify-content:space-between;width:100%;text-align:left;background:transparent;border:0;border-bottom:1px solid #eef0f7;
 border-radius:0;color:#334155;font-size:.72rem;padding:.42rem .2rem;min-height:0}
.st-key-askpanel .stButton button::after{content:"›";color:#94a3b8;font-size:1rem;margin-left:auto}
.st-key-askpanel .stButton button:hover{background:#f6f7fc;color:#1f78b4}
.try{font-size:.66rem;color:var(--muted);margin:10px 0 2px;font-weight:600}
.st-key-askpanel [data-testid="stForm"]{border:0;padding:0;margin-top:10px}
.st-key-askpanel [data-testid="stForm"] input{border-radius:12px;font-size:.74rem}
.fine{font-size:.6rem;color:#94a3b8;text-align:center;margin-top:8px}

@media (max-width:1100px){.card.kpis{grid-template-columns:repeat(2,1fr)}.grid{grid-template-columns:1fr!important}.tiles{grid-template-columns:repeat(2,1fr)}}
"""
