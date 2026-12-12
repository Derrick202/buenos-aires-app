"""
Buenos Aires Real Estate - Streamlit app
Run with:  streamlit run app.py
"""
import io
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from pipeline import (
    CAT_FEATURES, NUM_FEATURES, TARGET,
    build_dataset, find_csvs, predict_price, train_models,
)

DATA_DIR = Path(__file__).parent / "data"
LABELS = {
    TARGET: "Price (USD)",
    "surface_covered_in_m2": "Surface covered (m²)",
    "price_per_sqm": "Price per m² (USD)",
    "lat": "Latitude",
    "lon": "Longitude",
}
PAGES = ["Overview", "Explore the data", "Neighborhoods", "Model", "Price predictor"]

st.set_page_config(page_title="Buenos Aires Real Estate", page_icon="🏙️", layout="wide")
sns.set_theme(style="whitegrid")


# --------------------------------------------------------------------------
# Loading data (cached, so the heavy work only happens once)
# --------------------------------------------------------------------------
@st.cache_data(show_spinner="Reading and cleaning the data...")
def load_from_folder(folder: str) -> dict:
    return build_dataset([pd.read_csv(p) for p in find_csvs(folder)])


@st.cache_data(show_spinner="Reading and cleaning the data...")
def load_from_uploads(blobs: tuple) -> dict:
    return build_dataset([pd.read_csv(io.BytesIO(b)) for b in blobs])


@st.cache_resource(show_spinner="Training the models (this can take a minute the first time)...")
def get_models(df: pd.DataFrame) -> dict:
    return train_models(df)


def get_data() -> dict:
    if find_csvs(str(DATA_DIR)):
        return load_from_folder(str(DATA_DIR))

    st.title("🏙️ Buenos Aires Real Estate")
    st.info(
        "No data found. Put your `buenos-aires-real-estate-*.csv` files in the `data/` "
        "folder next to `app.py`, or upload them below."
    )
    uploads = st.file_uploader("Upload the CSV files", type="csv", accept_multiple_files=True)
    if not uploads:
        st.stop()
    return load_from_uploads(tuple(u.getvalue() for u in uploads))


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def show(fig):
    st.pyplot(fig)
    plt.close(fig)


def money(x: float) -> str:
    return f"${x:,.0f}"


def hist_and_box(series: pd.Series, label: str, bins: int, is_money: bool = True):
    fmt = money if is_money else (lambda v: f"{v:,.0f} m²")
    mean, median = series.mean(), series.median()
    q1, q3 = series.quantile([0.25, 0.75])

    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5), gridspec_kw={"width_ratios": [2, 1]})
    ax[0].hist(series, bins=bins, edgecolor="white", color="#4C78A8")
    ax[0].axvline(mean, color="red", ls="--", lw=2, label=f"Mean: {fmt(mean)}")
    ax[0].axvline(median, color="green", ls="--", lw=2, label=f"Median: {fmt(median)}")
    ax[0].axvspan(q1, q3, color="grey", alpha=0.3, label=f"IQR: {fmt(q1)} - {fmt(q3)}")
    ax[0].legend()
    ax[0].ticklabel_format(style="plain", axis="x")
    ax[0].set_xlabel(label)
    ax[0].set_ylabel("Frequency")
    ax[0].set_title(f"{label} distribution", fontweight="bold")
    sns.boxplot(x=series, ax=ax[1], color="#4C78A8")
    ax[1].set_xlabel(label)
    ax[1].set_title("Boxplot", fontweight="bold")
    plt.tight_layout()
    show(fig)


def filter_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Filters shown at the top of the Explore page."""
    with st.expander("Filters", expanded=True):
        c1, c2, c3 = st.columns(3)
        types = sorted(df["property_type"].unique())
        provs = sorted(df["province"].unique())
        sel_types = c1.multiselect("Property type", types, default=types)
        sel_provs = c2.multiselect("Province", provs, default=provs)
        lo, hi = int(df[TARGET].min()), int(df[TARGET].max())
        price = c3.slider("Price (USD)", lo, hi, (lo, hi), step=1000)
        hoods = sorted(df["neighborhood"].unique())
        sel_hoods = st.multiselect("Neighborhood (leave empty for all)", hoods)

    out = df[
        df["property_type"].isin(sel_types)
        & df["province"].isin(sel_provs)
        & df[TARGET].between(*price)
    ]
    if sel_hoods:
        out = out[out["neighborhood"].isin(sel_hoods)]
    return out


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------
def page_overview(data: dict):
    re_ = data["real_estate"]
    st.title("🏙️ Buenos Aires Real Estate")
    st.write(
        "An interactive version of the data analytics project: cleaning the listing data, "
        "exploring prices, and a model that estimates an apartment's price."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Listings (cleaned)", f"{len(re_):,}")
    c2.metric("Neighborhoods", f"{re_['neighborhood'].nunique():,}")
    c3.metric("Median price", money(re_[TARGET].median()))
    c4.metric("Median price per m²", money(re_["price_per_sqm"].median()))

    st.subheader("How the data was cleaned")
    st.write(
        "Each of the CSV files was cleaned the same way (split location and coordinates, "
        "drop unused columns, drop rows with missing values), combined, and then extreme "
        "values were removed."
    )
    funnel = pd.DataFrame(data["funnel"], columns=["Step", "Rows"])
    left, right = st.columns([1, 1])
    left.dataframe(funnel.style.format({"Rows": "{:,}"}), hide_index=True, use_container_width=True)
    right.bar_chart(funnel.set_index("Step")["Rows"])

    st.subheader("Cleaned data")
    st.dataframe(re_.head(200), use_container_width=True)
    st.download_button(
        "Download cleaned data (CSV)",
        re_.to_csv(index=False).encode("utf-8"),
        file_name="buenos_aires_cleaned.csv",
        mime="text/csv",
    )


def page_explore(data: dict):
    st.title("Explore the data")
    df = filter_panel(data["real_estate"])
    if df.empty:
        st.warning("No listings match these filters.")
        return
    st.caption(f"{len(df):,} listings match your filters.")

    t1, t2, t3, t4, t5 = st.tabs(
        ["Distributions", "Compare groups", "Relationships", "Map", "Correlations"]
    )

    with t1:
        col = st.selectbox(
            "Variable", [TARGET, "surface_covered_in_m2", "price_per_sqm"],
            format_func=LABELS.get,
        )
        bins = st.slider("Number of bars", 10, 100, 50)
        hist_and_box(df[col], LABELS[col], bins, is_money=(col != "surface_covered_in_m2"))

        a, b = st.columns(2)
        with a:
            st.write("**Listings by property type**")
            st.bar_chart(df["property_type"].value_counts())
        with b:
            st.write("**Listings by province**")
            st.bar_chart(df["province"].value_counts())

    with t2:
        c1, c2, c3 = st.columns(3)
        group = c1.selectbox("Group by", ["neighborhood", "province", "property_type"])
        metric = c2.selectbox(
            "Measure", [TARGET, "surface_covered_in_m2", "price_per_sqm"], format_func=LABELS.get
        )
        top_n = c3.slider("Show top N groups (by listings)", 3, 20, 10)
        order = df[group].value_counts().head(top_n).index.tolist()
        sub = df[df[group].isin(order)]

        fig, ax = plt.subplots(figsize=(10, max(3, 0.5 * len(order) + 1)))
        sns.boxplot(data=sub, x=metric, y=group, order=order, ax=ax, color="#4C78A8")
        ax.ticklabel_format(style="plain", axis="x")
        ax.set_xlabel(LABELS[metric])
        ax.set_title(f"{LABELS[metric]} by {group.replace('_', ' ')}", fontweight="bold")
        plt.tight_layout()
        show(fig)

        summary = (
            sub.groupby(group)[metric].agg(["count", "mean", "median", "std"]).round(2)
            .loc[order]
        )
        st.dataframe(summary, use_container_width=True)

    with t3:
        numeric = [TARGET, "surface_covered_in_m2", "price_per_sqm"]
        c1, c2, c3, c4 = st.columns(4)
        x = c1.selectbox("X axis", numeric, index=1, format_func=LABELS.get)
        y = c2.selectbox("Y axis", numeric, index=0, format_func=LABELS.get)
        hue = c3.selectbox("Colour by", ["None", "province", "property_type"])
        line = c4.checkbox("Trend line", value=True)

        sample = df.sample(min(len(df), 4000), random_state=1)
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.scatterplot(
            data=sample, x=x, y=y, hue=None if hue == "None" else hue,
            alpha=0.5, s=20, ax=ax,
        )
        if line:
            sns.regplot(data=sample, x=x, y=y, scatter=False, ax=ax, line_kws={"color": "red"})
        ax.set_xlabel(LABELS[x])
        ax.set_ylabel(LABELS[y])
        plt.tight_layout()
        show(fig)
        if len(df) > len(sample):
            st.caption(f"Showing a random sample of {len(sample):,} listings to keep this fast.")

        if x != y:
            r = df[x].corr(df[y])
            st.metric("Pearson correlation", f"{r:.2f}", help=f"{r**2:.1%} of the variation is shared")

    with t4:
        st.write("Each dot is one listing.")
        sample = df.sample(min(len(df), 5000), random_state=1)
        st.map(sample[["lat", "lon"]])

    with t5:
        cols = [TARGET, "surface_covered_in_m2", "price_per_sqm", "lat", "lon"]
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.heatmap(df[cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
        ax.set_xticklabels([LABELS[c] for c in cols], rotation=30, ha="right")
        ax.set_yticklabels([LABELS[c] for c in cols], rotation=0)
        ax.set_title("Correlation matrix", fontweight="bold")
        plt.tight_layout()
        show(fig)
        st.caption(
            "Bigger apartments cost more in total, but bigger properties tend to be "
            "cheaper per m² (negative correlation between size and price per m²)."
        )


def page_neighborhoods(data: dict):
    st.title("Neighborhoods")
    df = data["real_estate"]
    c1, c2 = st.columns(2)
    min_n = c1.slider("Minimum listings per neighborhood", 1, 100, 10)
    n = c2.slider("How many to show in each chart", 3, 15, 5)

    stats = (
        df.groupby("neighborhood")
        .agg(
            listings=(TARGET, "count"),
            median_price=(TARGET, "median"),
            median_price_per_sqm=("price_per_sqm", "median"),
            mean_price_per_sqm=("price_per_sqm", "mean"),
            std_price_per_sqm=("price_per_sqm", "std"),
        )
        .query("listings >= @min_n")
        .sort_values("median_price_per_sqm", ascending=False)
        .round(2)
    )
    if stats.empty:
        st.warning("No neighborhood has that many listings. Lower the minimum.")
        return

    n = min(n, len(stats))
    a, b = st.columns(2)
    with a:
        st.write(f"**Most expensive {n} (median price per m²)**")
        st.bar_chart(stats["median_price_per_sqm"].head(n))
    with b:
        st.write(f"**Least expensive {n} (median price per m²)**")
        st.bar_chart(stats["median_price_per_sqm"].tail(n))

    st.subheader("All neighborhoods")
    st.dataframe(stats, use_container_width=True)


def page_model(data: dict):
    st.title("Price model")
    st.write(
        "Two linear models (Ridge and Lasso, each with built-in tuning) are compared with a "
        "baseline that always guesses the average price. Features: surface area, latitude, "
        "longitude, neighborhood, province and property type."
    )
    res = get_models(data["real_estate"])
    metrics = res["metrics"]

    st.subheader("Model comparison")
    fmt = {c: "{:,.2f}" for c in metrics.columns}
    fmt.update({"Train R2": "{:.3f}", "Test R2": "{:.3f}"})
    st.dataframe(metrics.style.format(fmt), use_container_width=True)
    best = res["best_name"]
    st.success(
        f"Best model on the test set (lowest RMSE): **{best}** - "
        f"RMSE {money(metrics.loc[best, 'Test RMSE'])}, MAE {money(metrics.loc[best, 'Test MAE'])}, "
        f"R² {metrics.loc[best, 'Test R2']:.3f}. Trained on {res['n_rows']:,} apartments."
    )

    st.subheader("Lasso: which features matter most?")
    coefs = res["coefs"]
    st.caption(
        f"Lasso kept {(coefs != 0).sum()} of {len(coefs)} features "
        f"(best alpha = {res['lasso_alpha']:g}). Positive = pushes the price up."
    )
    top = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(15)[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    top.plot(kind="barh", ax=ax, color=["#54A24B" if v > 0 else "#E45756" for v in top])
    ax.set_xlabel("Coefficient (USD per 1 standard deviation)")
    ax.set_ylabel("")
    plt.tight_layout()
    show(fig)

    st.subheader("How good are the predictions?")
    chosen = st.radio("Model to inspect", ["RidgeCV", "LassoCV"],
                      index=0 if best == "RidgeCV" else 1, horizontal=True)
    model = res["models"][chosen]
    y_tr, y_te = res["y_train"], res["y_test"]
    p_tr, p_te = model.predict(res["X_train"]), model.predict(res["X_test"])

    rng = np.random.default_rng(1)
    idx_tr = rng.choice(len(y_tr), size=min(len(y_tr), 4000), replace=False)
    idx_te = rng.choice(len(y_te), size=min(len(y_te), 4000), replace=False)

    a, b = st.columns(2)
    with a:
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(y_tr.iloc[idx_tr], p_tr[idx_tr], alpha=0.25, label="Training")
        ax.scatter(y_te.iloc[idx_te], p_te[idx_te], alpha=0.35, color="green", label="Test")
        lims = [min(y_tr.min(), p_tr.min()), max(y_tr.max(), p_tr.max())]
        ax.plot(lims, lims, color="red", lw=2, label="Perfect prediction")
        ax.set_xlabel("Actual price (USD)")
        ax.set_ylabel("Predicted price (USD)")
        ax.set_title("Predicted vs actual", fontweight="bold")
        ax.ticklabel_format(style="plain")
        ax.legend()
        plt.tight_layout()
        show(fig)
    with b:
        resid = y_te.to_numpy() - p_te
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(p_te[idx_te], resid[idx_te], alpha=0.4, color="green", s=20)
        ax.axhline(0, color="red", ls="--", lw=2)
        ax.set_xlabel("Predicted price (USD)")
        ax.set_ylabel("Residual (actual - predicted)")
        ax.set_title("Test-set residuals", fontweight="bold")
        ax.ticklabel_format(style="plain")
        plt.tight_layout()
        show(fig)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Mean residual", money(resid.mean()))
    m2.metric("Std of residuals", money(resid.std()))
    m3.metric("Largest over-prediction", money(resid.min()))
    m4.metric("Largest under-prediction", money(resid.max()))


def page_predictor(data: dict):
    st.title("Price predictor")
    st.write("Describe an apartment and the model will estimate its asking price.")
    res = get_models(data["real_estate"])
    best = res["best_name"]
    model = res["models"][best]

    apts = data["real_estate"][data["real_estate"]["property_type"].str.contains("apartment")]
    hood_info = apts.groupby("neighborhood").agg(
        province=("province", lambda s: s.mode().iloc[0]),
        lat=("lat", "median"),
        lon=("lon", "median"),
        ppsqm=("price_per_sqm", "median"),
    )

    c1, c2, c3 = st.columns(3)
    hood = c1.selectbox("Neighborhood", sorted(hood_info.index))
    smin, smax = float(apts["surface_covered_in_m2"].min()), float(apts["surface_covered_in_m2"].max())
    surface = c2.number_input(
        "Surface covered (m²)", min_value=smin, max_value=smax,
        value=float(apts["surface_covered_in_m2"].median()), step=1.0,
    )
    ptype = c3.selectbox("Property type", sorted(apts["property_type"].unique()))

    info = hood_info.loc[hood]
    with st.expander("Location details (filled in automatically)"):
        province = st.text_input("Province", info["province"])
        lat = st.number_input("Latitude", value=float(info["lat"]), format="%.5f")
        lon = st.number_input("Longitude", value=float(info["lon"]), format="%.5f")

    price = max(predict_price(model, surface, hood, province, ptype, lat, lon), 0.0)
    mae = res["metrics"].loc[best, "Test MAE"]

    st.divider()
    a, b, c = st.columns(3)
    a.metric("Estimated price", money(price))
    b.metric("Typical error (±)", money(mae), help="Average absolute error of the model on unseen data.")
    c.metric("Neighborhood median × size", money(info["ppsqm"] * surface),
             help="Neighborhood's median price per m² times this size, as a sanity check.")
    st.caption(f"Estimate from the {best} model. It is a rough guide, not a valuation.")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    data = get_data()
    st.sidebar.title("Buenos Aires Real Estate")
    page = st.sidebar.radio("Go to", PAGES)
    st.sidebar.caption("Data: Properati listings")

    {
        "Overview": page_overview,
        "Explore the data": page_explore,
        "Neighborhoods": page_neighborhoods,
        "Model": page_model,
        "Price predictor": page_predictor,
    }[page](data)


main()
