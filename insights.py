"""
"Ask the data": answers to common questions, calculated directly from the listings.
This is rule-based (no external AI): each question maps to a calculation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import ui
from pipeline import TARGET

SIZE = "surface_covered_in_m2"
PPM = "price_per_sqm"

QUESTIONS = [
    "Which neighborhood is the most expensive?",
    "Where is the best value per m²?",
    "How much does size drive price?",
    "Which areas have the most listings?",
    "What does a typical listing look like?",
    "How accurate is the price model?",
    "Any data quality red flags?",
]

KEYWORDS = [
    (("expensive", "priciest", "highest", "luxury", "costly"), 0),
    (("cheap", "value", "afford", "bargain", "lowest", "budget"), 1),
    (("size", "surface", "m2", "bigger", "larger", "square"), 2),
    (("most listings", "popular", "busiest", "count", "common", "listings"), 3),
    (("typical", "average", "median", "overview", "summary"), 4),
    (("model", "accura", "predict", "error", "r2", "forecast"), 5),
    (("quality", "outlier", "missing", "clean", "flag", "removed"), 6),
]


def route(text: str) -> int | None:
    t = text.lower()
    for words, idx in KEYWORDS:
        if any(w in t for w in words):
            return idx
    return None


def _hoods(df: pd.DataFrame, min_n: int = 10) -> pd.DataFrame:
    g = df.groupby("neighborhood")
    s = pd.DataFrame({"n": g.size(), "ppsqm": g[PPM].median(), "price": g[TARGET].median()})
    big = s[s["n"] >= min_n]
    return big if len(big) >= 3 else s


def answer(idx: int, df: pd.DataFrame, data: dict, get_model) -> str:
    city = df[PPM].median()
    if idx == 0:
        s = _hoods(df).sort_values("ppsqm", ascending=False)
        top = s.iloc[0]
        more = "".join(f"<li><b>{ui.esc(k)}</b> · {ui.usd(r['ppsqm'])}/m²</li>" for k, r in s.iloc[1:4].iterrows())
        return (f"<b>{ui.esc(s.index[0])}</b> leads at {ui.usd(top['ppsqm'])} per m² (median of {int(top['n']):,} listings), "
                f"{top['ppsqm'] / city - 1:.0%} above the {ui.usd(city)} median.<ul>{more}</ul>")
    if idx == 1:
        s = _hoods(df).sort_values("ppsqm")
        rows = "".join(f"<li><b>{ui.esc(k)}</b> · {ui.usd(r['ppsqm'])}/m² · {int(r['n']):,} listings</li>" for k, r in s.head(4).iterrows())
        return f"The lowest price per m² (neighborhoods with enough listings):<ul>{rows}</ul>"
    if idx == 2:
        r = df[TARGET].corr(df[SIZE])
        slope = np.polyfit(df[SIZE], df[TARGET], 1)[0]
        rpm = df[PPM].corr(df[SIZE])
        return (f"Size and price have a correlation of <b>{r:.2f}</b>, so size alone explains about <b>{r * r:.0%}</b> of the price variation. "
                f"Each extra m² goes with roughly <b>{ui.usd(slope)}</b> more on average. "
                f"Price per m² vs size is {rpm:.2f}: {'bigger places are cheaper per m²' if rpm < 0 else 'no clear discount for bigger places'}. "
                f"The rest comes mostly from location.")
    if idx == 3:
        c = df["neighborhood"].value_counts()
        rows = "".join(f"<li><b>{ui.esc(k)}</b> · {v:,} ({v / len(df):.1%})</li>" for k, v in c.head(4).items())
        return f"The busiest neighborhoods in view:<ul>{rows}</ul>Together the top 4 hold {c.head(4).sum() / len(df):.0%} of listings."
    if idx == 4:
        pt = df["property_type"].value_counts().index[0]
        return (f"The typical listing is a <b>{ui.esc(pt)}</b> of <b>{df[SIZE].median():.0f} m²</b> asking <b>{ui.usd(df[TARGET].median(), short=False)}</b>, "
                f"about {ui.usd(city)} per m².")
    if idx == 5:
        res = get_model()
        m, best = res["metrics"], res["best_name"]
        return (f"The best model is <b>{best}</b>. On unseen apartments it is off by about <b>{ui.usd(m.loc[best, 'Test MAE'])}</b> on average "
                f"and explains <b>{m.loc[best, 'Test R2']:.0%}</b> of price variation (R²). "
                f"It beats the average-price baseline by {1 - m.loc[best, 'Test RMSE'] / m.loc['Baseline', 'Test RMSE']:.0%}. Open the Model tab for details.")
    if idx == 6:
        f = data["funnel"]
        raw, clean = f[0][1], f[-1][1]
        miss = f[0][1] - f[1][1]
        return (f"Of <b>{raw:,}</b> raw rows, <b>{clean:,}</b> ({clean / raw:.0%}) were kept. "
                f"<b>{miss:,}</b> had missing values and the rest were trimmed as outliers (extreme prices, sizes and price per m²). "
                f"Listings with unusual size-to-price ratios may still hide data-entry errors.")
    return "I can answer questions about prices, neighborhoods, size, the model and data quality. Try one of the suggestions below."
