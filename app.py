"""
Baires - Buenos Aires real estate dashboard
Run with:  streamlit run app.py
"""
import io
from pathlib import Path

import pandas as pd
import streamlit as st

import insights
import ui
import views
from pipeline import TARGET, build_dataset, find_csvs, train_models

DATA_DIR = Path(__file__).parent / "data"
PAGES = ["Overview", "Neighborhoods", "Market map", "Model", "Price predictor"]

st.set_page_config(page_title="Baires · Real estate intelligence", page_icon="🏙️",
                   layout="wide", initial_sidebar_state="collapsed")
st.markdown(f"<style>{ui.CSS}</style>", unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Data + model (cached so the heavy work happens once)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Reading and cleaning the data...")
def load_from_folder(folder: str) -> dict:
    return build_dataset([pd.read_csv(p) for p in find_csvs(folder)])


@st.cache_resource(show_spinner="Reading and cleaning the data...")
def load_from_uploads(blobs: tuple) -> dict:
    return build_dataset([pd.read_csv(io.BytesIO(b)) for b in blobs])


@st.cache_resource(show_spinner="Training the price models (about a minute the first time)...")
def get_models(_df: pd.DataFrame, token: tuple) -> dict:
    return train_models(_df)


def models_for(full: pd.DataFrame) -> dict:
    return get_models(full, (len(full), round(float(full[TARGET].sum()))))


def get_data() -> dict:
    if find_csvs(str(DATA_DIR)):
        return load_from_folder(str(DATA_DIR))
    st.markdown(ui.logo(), unsafe_allow_html=True)
    st.markdown(
        ui.page(ui.card("No data found",
                        "Put your buenos-aires-real-estate-*.csv files in the data folder next to app.py, "
                        "or upload them below.", '<div style="height:6px"></div>', cls="glow")),
        unsafe_allow_html=True,
    )
    uploads = st.file_uploader("Upload the CSV files", type="csv", accept_multiple_files=True)
    if not uploads:
        st.stop()
    return load_from_uploads(tuple(u.getvalue() for u in uploads))


# --------------------------------------------------------------------------
# Header: logo, page tabs and filters
# --------------------------------------------------------------------------
def pick_page() -> str:
    if hasattr(st, "segmented_control"):
        sel = st.segmented_control("Page", PAGES, default=PAGES[0], key="page_choice",
                                   label_visibility="collapsed")
        if sel:  # clicking the active tab would deselect it, so remember the last one
            st.session_state["_last_page"] = sel
        return st.session_state.get("_last_page", PAGES[0])
    return st.radio("Page", PAGES, horizontal=True, label_visibility="collapsed")


def header(full: pd.DataFrame) -> tuple:
    c_logo, c_nav, c_filters = st.columns([1.25, 3.0, 3.4], vertical_alignment="center", gap="medium")
    c_logo.markdown(ui.logo(), unsafe_allow_html=True)
    with c_nav:
        page = pick_page()
    with c_filters:
        a, b, c = st.columns(3)
        off = page in ("Model", "Price predictor")
        prov = a.selectbox("Province", ["All", *sorted(full["province"].unique())], key="f_prov",
                           format_func=lambda x: ui.short_name(x, 24), disabled=off)
        ptype = b.selectbox("Property type", ["All", *sorted(full["property_type"].unique())], key="f_type", disabled=off)
        tier = c.selectbox("Price tier", ["All", *views.TIERS], key="f_tier", disabled=off)
    return page, prov, ptype, tier


def apply_filters(full: pd.DataFrame, ctx: dict, prov: str, ptype: str, tier: str) -> pd.DataFrame:
    df = full
    if prov != "All":
        df = df[df["province"] == prov]
    if ptype != "All":
        df = df[df["property_type"] == ptype]
    if tier != "All":
        df = views.add_tiers(df, ctx)
        df = df[df["tier"] == tier]
    return df


# --------------------------------------------------------------------------
# Right-hand panels
# --------------------------------------------------------------------------
def _ask(idx=None):
    """Callback for the question buttons and the text box (runs before the rerun)."""
    df, data = st.session_state["_ctx"]
    if idx is None:
        text = st.session_state.get("askbox", "").strip()
        if not text:
            return
        q, idx = text, insights.route(text)
        idx = -1 if idx is None else idx
    else:
        q = insights.QUESTIONS[idx]
    a = insights.answer(idx, df, data, lambda: models_for(data["real_estate"]))
    chat = st.session_state.setdefault("chat", [])
    chat.append((q, a))
    st.session_state["chat"] = chat[-3:]


def ask_panel(df: pd.DataFrame, data: dict):
    st.session_state["_ctx"] = (df, data)
    with st.container(border=True, key="askpanel"):
        st.markdown(ui.chat_html(st.session_state.get("chat", []), len(df),
                                 df["neighborhood"].nunique(), df["province"].nunique()),
                    unsafe_allow_html=True)
        st.markdown('<div class="try">Try asking</div>', unsafe_allow_html=True)
        for i, q in enumerate(insights.QUESTIONS):
            st.button(q, key=f"q{i}", on_click=_ask, args=(i,), use_container_width=True)
        with st.form("askform", clear_on_submit=True, border=False):
            st.text_input("Ask", key="askbox", placeholder="Ask about prices, areas or the model",
                          label_visibility="collapsed")
            st.form_submit_button("Ask", on_click=_ask, use_container_width=True)
        st.markdown('<div class="fine">Answers are calculated from your listings. Nothing leaves this app.</div>',
                    unsafe_allow_html=True)


def predictor_inputs(apts: pd.DataFrame) -> tuple:
    info = apts.groupby("neighborhood").agg(
        province=("province", lambda s: s.value_counts().index[0]),
        lat=("lat", "median"), lon=("lon", "median"), n=("province", "size"),
    )
    with st.container(border=True, key="inputpanel"):
        st.markdown(
            '<div class="ap-h"><div class="ap-orb"></div><div><div class="c-t">Describe the apartment</div>'
            '<div class="c-s">The estimate updates as you change things</div></div></div>',
            unsafe_allow_html=True,
        )
        hoods = sorted(info.index)
        default = info["n"].idxmax()
        hood = st.selectbox("Neighborhood", hoods, index=hoods.index(default))
        size = apts["surface_covered_in_m2"]
        surface = st.slider("Surface covered (m²)", int(size.min()), int(size.max()), int(size.median()))
        ptype = st.selectbox("Property type", sorted(apts["property_type"].unique()))
        row = info.loc[hood]
        with st.expander("Location details (filled in automatically)"):
            province = st.text_input("Province", row["province"], key=f"prov_{hood}")
            lat = st.number_input("Latitude", value=float(row["lat"]), format="%.5f", key=f"lat_{hood}")
            lon = st.number_input("Longitude", value=float(row["lon"]), format="%.5f", key=f"lon_{hood}")
        st.markdown('<div class="fine">An estimate from a simple model, not a valuation.</div>', unsafe_allow_html=True)
    return hood, float(surface), ptype, province, lat, lon


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    data = get_data()
    full = data["real_estate"]
    ctx = views.prepare(full)

    page, prov, ptype, tier = header(full)
    left, right = st.columns([3.35, 1.15], gap="medium")

    if page in ("Overview", "Neighborhoods", "Market map"):
        df = apply_filters(full, ctx, prov, ptype, tier)
        with right:
            if len(df):
                ask_panel(df, data)
        with left:
            if df.empty:
                st.markdown(ui.empty_state("No listings match these filters. Try widening them."), unsafe_allow_html=True)
            else:
                build = {"Overview": views.overview, "Neighborhoods": views.neighborhoods, "Market map": views.market}[page]
                st.markdown(build(df, full, ctx), unsafe_allow_html=True)

    elif page == "Model":
        res = models_for(full)
        with right:
            ask_panel(full, data)
        with left:
            st.markdown(views.model_page(res), unsafe_allow_html=True)

    else:  # Price predictor
        res = models_for(full)
        apts = full[full["property_type"].str.contains("apartment")]
        with right:
            hood, surface, pt, province, lat, lon = predictor_inputs(apts)
        with left:
            st.markdown(views.predictor_page(res, apts, hood, surface, pt, province, lat, lon),
                        unsafe_allow_html=True)


main()
