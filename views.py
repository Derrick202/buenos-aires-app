"""
Builds the HTML for each dashboard page from the data.
No Streamlit in here, so the same code can be previewed or tested anywhere.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import ui
from pipeline import TARGET, predict_price

SIZE = "surface_covered_in_m2"
PPM = "price_per_sqm"
TIERS = list(ui.TIER_COLORS)


# ------------------------------------------------------------------ helpers
def prepare(full: pd.DataFrame) -> dict:
    """Numbers that stay fixed while the user plays with the filters."""
    order = full["province"].value_counts().index.tolist()
    return {
        "colors": {p: ui.PALETTE[i % len(ui.PALETTE)] for i, p in enumerate(order)},
        "tier_cuts": full[TARGET].quantile([0.25, 0.5, 0.75]).tolist(),
        "size_cuts": full[SIZE].quantile([1 / 3, 2 / 3]).tolist(),
        "city_ppm": float(full[PPM].median()),
        "city_price": float(full[TARGET].median()),
    }


def add_tiers(df: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    df = df.copy()
    df["tier"] = pd.cut(df[TARGET], bins=[-np.inf, *ctx["tier_cuts"], np.inf], labels=TIERS)
    lo, hi = ctx["size_cuts"]
    labels = [f"Compact · under {lo:.0f} m²", f"Medium · {lo:.0f}–{hi:.0f} m²", f"Large · {hi:.0f}+ m²"]
    df["size_class"] = pd.cut(df[SIZE], bins=[-np.inf, lo, hi, np.inf], labels=labels)
    return df


def hood_stats(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("neighborhood")
    return pd.DataFrame({
        "n": g.size(),
        "price": g[TARGET].median(),
        "p25": g[TARGET].quantile(0.25),
        "p75": g[TARGET].quantile(0.75),
        "ppsqm": g[PPM].median(),
        "size": g[SIZE].median(),
        "province": g["province"].agg(lambda s: s.value_counts().index[0]),
    })


def _busy(stats: pd.DataFrame, min_n: int = 5, floor: int = 4) -> pd.DataFrame:
    big = stats[stats["n"] >= min_n]
    return big if len(big) >= floor else stats


def _present_colors(df: pd.DataFrame, ctx: dict) -> dict:
    return {p: c for p, c in ctx["colors"].items() if p in set(df["province"])}


# ------------------------------------------------------------------ overview
def overview(df: pd.DataFrame, full: pd.DataFrame, ctx: dict) -> str:
    n = len(df)
    q1, med, q3 = df[TARGET].quantile([0.25, 0.5, 0.75])
    ppm = df[PPM].median()
    s1, sz, s3 = df[SIZE].quantile([0.25, 0.5, 0.75])
    counts = df["neighborhood"].value_counts()
    stats = hood_stats(df)

    kpis = [
        {"label": "Listings", "value": f"{n:,}",
         "sub": f'<b class="d-pos">{n / len(full):.0%}</b> of all cleaned listings',
         "spark": counts.head(30).to_numpy(), "color": "#1f78b4"},
        {"label": "Median price", "value": ui.usd(med),
         "sub": f"Middle half: {ui.usd(q1)} – {ui.usd(q3)}", "spark": ui.density(df[TARGET]), "color": "#8e6bd8"},
        {"label": "Price per m²", "value": ui.usd(ppm),
         "sub": (ui.delta_html(ppm / ctx["city_ppm"] - 1, "vs all listings") if abs(ppm / ctx["city_ppm"] - 1) >= 0.005 else "Median of all listings"),
         "spark": ui.density(df[PPM]), "color": "#1a9b6c"},
        {"label": "Median size", "value": f"{sz:.0f} m²",
         "sub": f"Middle half: {s1:.0f} – {s3:.0f} m²", "spark": ui.density(df[SIZE]), "color": "#f2a900"},
        {"label": "Neighborhoods", "value": f"{df['neighborhood'].nunique():,}",
         "sub": f"{int((counts >= 20).sum())} with 20+ listings",
         "spark": np.sort(stats["ppsqm"].to_numpy()), "color": "#d9638a"},
    ]

    busy = _busy(stats, 3, 6)
    colors = _present_colors(df, ctx)
    orbit_card = ui.card(
        "Neighborhood orbit",
        "Each neighborhood circles on a ring by price per m². Inner rings are pricier. Size = listings, colour = province.",
        ui.orbit(busy, colors) + ui.legend(colors),
        right=f"<b>{ui.usd(ppm)}</b><span>median price per m²</span>", cls="glow",
    )

    top5 = counts.head(5).index.tolist()
    lo, hi = df[TARGET].quantile([0.01, 0.99])
    items = []
    for i, name in enumerate(top5):
        sub = df[df["neighborhood"] == name]
        items.append({
            "name": name, "color": ui.PALETTE[i % len(ui.PALETTE)], "median": sub[TARGET].median(),
            "delta": ui.delta_html(sub[TARGET].median() / med - 1, "vs all"),
            "curve": ui.density(sub[TARGET], rng=(lo, hi)),
        })
    profile = ui.card("Price profile", "How asking prices are spread in the 5 busiest neighborhoods", ui.profile_list(items), cls="glow")
    return ui.page(ui.kpi_strip(kpis), ui.grid(orbit_card, profile, cols="1.55fr 1fr"))


# ------------------------------------------------------------- neighborhoods
def neighborhoods(df: pd.DataFrame, full: pd.DataFrame, ctx: dict) -> str:
    stats = hood_stats(df)
    big = _busy(stats, 5, 4)
    colors = _present_colors(df, ctx)
    x_med, y_med = df[SIZE].median(), df[PPM].median()
    total_big = big["n"].sum()

    quads = [("Small & pricey", "#d9638a", lambda s: (s["size"] < x_med) & (s["ppsqm"] >= y_med)),
             ("Large & pricey", "#f2a900", lambda s: (s["size"] >= x_med) & (s["ppsqm"] >= y_med)),
             ("Small & affordable", "#5aa9e6", lambda s: (s["size"] < x_med) & (s["ppsqm"] < y_med)),
             ("Large & affordable", "#1a9b6c", lambda s: (s["size"] >= x_med) & (s["ppsqm"] < y_med))]
    tiles = []
    for name, color, f in quads:
        sub = big[f(big)]
        tiles.append({"name": name.upper(), "color": color, "count": len(sub),
                      "share": sub["n"].sum() / total_big if total_big else 0,
                      "ppsqm": sub["ppsqm"].median() if len(sub) else 0})

    vmap = ui.card(
        "Value map",
        "Where do neighborhoods sit between size and price per m²? Dashed lines mark the median listing.",
        ui.value_map(big, colors, x_med, y_med) + ui.quad_tiles(tiles) + ui.legend(colors),
        right=f"<b>{len(big)}</b><span>neighborhoods plotted</span>", cls="glow",
    )

    top = stats.sort_values("n", ascending=False).head(8)
    rows = [{"name": k, "p25": r["p25"], "med": r["price"], "p75": r["p75"],
             "color": ctx["colors"].get(r["province"], "#1f78b4")} for k, r in top.iterrows()]
    vmax = max(r["p75"] for r in rows) * 1.05
    ladder = ui.card(
        "Price ladder", "Middle half of asking prices (bar) and the median (black tick)",
        ui.range_bars(rows, vmax, df[TARGET].median()),
        right=f"<b>{ui.usd(df[TARGET].median())}</b><span>median price</span>",
    )

    tab = stats.sort_values("n", ascending=False).head(10)
    share = tab["n"] / len(df)
    trows = [{"name": k, "color": ctx["colors"].get(r["province"], "#1f78b4"), "price": r["price"],
              "share": share[k], "share_max": share.max(), "ppsqm": r["ppsqm"],
              "delta": r["ppsqm"] / y_med - 1, "size": r["size"]} for k, r in tab.iterrows()]
    table = ui.card("Top neighborhoods", "Ranked by number of listings. Change in price per m² is against all listings in view.", ui.rank_table(trows))
    return ui.page(vmap, ui.grid(ladder, table, cols="1fr 1.35fr"))


# ------------------------------------------------------------------- market
def market(df: pd.DataFrame, full: pd.DataFrame, ctx: dict) -> str:
    d = add_tiers(df, ctx)
    top = d["province"].value_counts().head(5).index
    prov = d["province"].where(d["province"].isin(top), "Other")
    colors = {**ctx["colors"], "Other": "#94a3b8"}
    flow = ui.card(
        "How listings flow",
        "From location, to price tier, to size. Hover a band to see the count. Tiers are the quartiles of all asking prices.",
        ui.sankey(prov, d["tier"], d["size_class"], colors),
        right=f"<b>{len(d):,}</b><span>listings in view</span>", cls="glow",
    )

    svg, lo, hi = ui.geo_scatter(d)
    geo = ui.card(
        "Geography", "Each dot is a listing, coloured by price per m² (5th to 95th percentile).",
        svg + ui.gradient_legend(lo, hi),
    )

    rows = []
    for p in d["province"].value_counts().head(6).index:
        sub = d[d["province"] == p]
        mix = sub["tier"].value_counts(normalize=True).reindex(TIERS).fillna(0)
        rows.append({"name": p, "n": len(sub), "mix": mix.to_dict()})
    mix_card = ui.card("Price tier mix", "Share of each province's listings in each price tier", ui.tier_mix(rows))
    return ui.page(flow, ui.grid(geo, mix_card, cols="1.15fr 1fr"))


# -------------------------------------------------------------------- model
def model_page(res: dict) -> str:
    m, best = res["metrics"], res["best_name"]
    base = m.loc["Baseline", "Test RMSE"]
    b = m.loc[best]
    kpis = [
        {"label": "Test R²", "value": f"{b['Test R2']:.2f}", "sub": f"Train R² {b['Train R2']:.2f}", "color": "#1a9b6c"},
        {"label": "Test RMSE", "value": ui.usd(b["Test RMSE"]), "sub": f"Guessing the mean: {ui.usd(base)}", "color": "#8e6bd8"},
        {"label": "Test MAE", "value": ui.usd(b["Test MAE"]), "sub": "Typical miss on unseen listings", "color": "#f2a900"},
        {"label": "Beats the baseline by", "value": f"{1 - b['Test RMSE'] / base:.0%}",
         "sub": "Lower RMSE than always guessing the average", "color": "#1f78b4"},
        {"label": "Trained on", "value": f"{res['n_rows']:,}", "sub": "apartments · 80/20 train/test split", "color": "#d9638a"},
    ]
    y_te = res["y_test"].to_numpy()
    pred = res["models"][best].predict(res["X_test"])
    resid = y_te - pred

    c1 = ui.card("Model comparison", "Test-set RMSE (shorter bar = better). The baseline always guesses the average price.",
                 ui.compare_bars(m, best) + (
                     '<div class="tiles" style="grid-template-columns:repeat(2,1fr);margin-top:22px">'
                     f'<div class="tile" style="--c:#8e6bd8"><div class="tile-t">TRAIN R²</div><div class="tile-v">{b["Train R2"]:.2f}</div>'
                     f'<div class="tile-s">Fit on the data it learned from</div></div>'
                     f'<div class="tile" style="--c:#1a9b6c"><div class="tile-t">TEST R²</div><div class="tile-v">{b["Test R2"]:.2f}</div>'
                     f'<div class="tile-s">{"Similar to train: little overfitting" if abs(b["Train R2"] - b["Test R2"]) < 0.05 else "Gap vs train: some overfitting"}</div></div></div>'))
    c2 = ui.card("Predicted vs actual", f"{best} on unseen listings. Dashed line = perfect prediction, shaded band = ± typical miss.",
                 ui.pred_vs_actual(y_te, pred, b["Test MAE"]))
    c3 = ui.card("What drives the price", f"Lasso coefficients, per 1 standard deviation. Kept {(res['coefs'] != 0).sum()} of {len(res['coefs'])} features.",
                 ui.drivers(res["coefs"]))
    stats = (f'<div class="tiles" style="grid-template-columns:repeat(3,1fr)">'
             f'<div class="tile" style="--c:#1a9b6c"><div class="tile-t">MEAN RESIDUAL</div><div class="tile-v">{ui.usd(resid.mean())}</div></div>'
             f'<div class="tile" style="--c:#5aa9e6"><div class="tile-t">STD OF RESIDUALS</div><div class="tile-v">{ui.usd(resid.std())}</div></div>'
             f'<div class="tile" style="--c:#d9638a"><div class="tile-t">WORST MISS</div><div class="tile-v">{ui.usd(np.abs(resid).max())}</div></div></div>')
    c4 = ui.card("Residuals", "Actual minus predicted price. A tall bar at zero means errors are balanced.", ui.resid_hist(resid) + stats)
    return ui.page(ui.kpi_strip(kpis), ui.grid(c1, c2, cols="1fr 1.25fr"), ui.grid(c3, c4, cols="1fr 1fr"))


# ---------------------------------------------------------------- predictor
def predictor_page(res: dict, apts: pd.DataFrame, hood: str, surface: float, ptype: str,
                   province: str, lat: float, lon: float) -> str:
    best = res["best_name"]
    mae = float(res["metrics"].loc[best, "Test MAE"])
    est = max(predict_price(res["models"][best], surface, hood, province, ptype, lat, lon), 0.0)
    sub = apts[apts["neighborhood"] == hood]
    p25, med, p75 = sub[TARGET].quantile([0.25, 0.5, 0.75]) if len(sub) else (est * .8, est, est * 1.2)
    hood_ppm = sub[PPM].median() if len(sub) else est / surface
    est_ppm = est / surface if surface else 0

    minis = ui.grid(
        ui.mini_stat("Estimated per m²", ui.usd(est_ppm), ui.delta_html(est_ppm / hood_ppm - 1, "vs neighborhood") if hood_ppm else ""),
        ui.mini_stat("Neighborhood median", ui.usd(med), f"{len(sub):,} apartment listings"),
        ui.mini_stat("Neighborhood price / m²", ui.usd(hood_ppm), "median of listings"),
        ui.mini_stat("Typical model miss", "± " + ui.usd(mae), f"{best} on unseen listings"),
        cols="repeat(4,1fr)",
    )
    model = res["models"][best]
    lo_s, hi_s = max(float(apts[SIZE].min()), 20.0), min(float(apts[SIZE].max()), 220.0)
    sizes = np.linspace(lo_s, hi_s, 26)
    pts = [(s_, max(predict_price(model, s_, hood, province, ptype, lat, lon), 0.0)) for s_ in sizes]
    curve = ui.card(f"Price vs size in {ui.esc(hood)}", "Model estimate as the apartment gets bigger. The dot is your selection.",
                    ui.size_curve(pts, float(np.clip(surface, lo_s, hi_s))))

    hs = hood_stats(apts)
    hs = hs[hs["n"] >= 5] if (hs["n"] >= 5).sum() >= 6 else hs
    hs = hs.sort_values("ppsqm")
    if hood in hs.index:
        pos = list(hs.index).index(hood)
        a = max(0, min(pos - 3, len(hs) - 7))
        near = hs.iloc[a:a + 7]
    else:
        near = hs.head(7)
    rows = [{"name": k, "value": r["ppsqm"] * surface, "highlight": k == hood,
             "color": "#7c5cff" if k == hood else "#cbd5e1"} for k, r in near.iterrows()]
    around = ui.card(f"The same {surface:.0f} m² elsewhere", "Typical price at each neighborhood's median price per m²", ui.simple_bars(rows))
    return ui.page(ui.estimate_card(est, mae, p25, med, p75, hood, surface), minis, ui.grid(curve, around, cols="1.4fr 1fr"))
