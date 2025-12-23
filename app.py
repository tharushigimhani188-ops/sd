# -*- coding: utf-8 -*-
"""
Carrying Capacity DSS (single-folder Streamlit app)

Put these files in the SAME folder as app_final.py (rename to app.py when ready):
- All.geojson  (preferred) OR All.shp + .dbf + .shx + .prj + .cpg
- all_with_QLI.xlsx  (optional)
- Forest Cover.geojson (optional)
- Water Bodies.geojson (optional)
- Wildlife Conservation Area.geojson (optional)
- Area Above 5000 feet.geojson (optional)
- Low Risk Areas to Disasters.geojson (optional)
- sd_model.png (optional – SD diagram image)
"""

import os, json
import numpy as np
import pandas as pd
import geopandas as gpd
import plotly.graph_objects as go
import streamlit as st
import folium
from streamlit_folium import st_folium

# ---------------- Page config ----------------
st.set_page_config(page_title="Carrying Capacity DSS", page_icon="🧭", layout="wide")
ROOT = os.path.dirname(__file__)
def pth(name: str) -> str:
    return os.path.join(ROOT, name)

# ---------------- CSS (fix invisible text) ----------------
st.markdown(
    """
<style>
.stApp{
  background: radial-gradient(1100px 650px at 35% 10%, #0b2a4a 0%, #06101f 45%, #040a14 100%) !important;
}
html, body, [class*="css"]{color:#eef5ff;}
h1,h2,h3,h4{color:#ffffff !important; opacity:1 !important;}
[data-testid="stSidebar"]{
  background: rgba(3,9,18,0.90) !important;
  border-right: 1px solid rgba(140,190,255,0.18);
}
[data-testid="stSidebar"] *{color:#eef5ff !important; opacity:1 !important;}
.stTabs [role="tab"]{color:#eaf2ff !important;}
.stTabs [role="tab"][aria-selected="true"]{color:#ffffff !important; font-weight:700;}
.stTabs [data-baseweb="tab-highlight"]{background:#ff4b4b !important;}
div[data-testid="metric-container"]{
  background: rgba(255,255,255,0.12) !important;
  border: 1px solid rgba(255,255,255,0.22) !important;
  border-radius: 16px !important;
  padding: 14px !important;
}
div[data-testid="metric-container"] *{color:#ffffff !important; opacity:1 !important;}
label, .stTextInput label, .stSelectbox label, .stCheckbox label {color:#eaf2ff !important; opacity:1 !important;}
footer{visibility:hidden;}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------- Helpers ----------------
def to_num(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(s, errors="coerce")

def infer_cols(gdf: gpd.GeoDataFrame) -> dict:
    low = {c.lower(): c for c in gdf.columns}
    def pick(cands):
        for c in cands:
            if c.lower() in low:
                return low[c.lower()]
        return None
    return {
        "name": pick(["GND_N", "GND_NAME", "NAME", "Name"]),
        "sector": pick(["SECTOR_N", "SECTOR", "Sector"]),
        "district": pick(["Dist_Code", "DISTRICT_C", "District Code", "DistrictCode"]),
        "pop2024": pick(["2024 pop", "POP_2024", "pop_2024", "Pop_2024", "Population_2024"]),
        "pop2022": pick(["2022 pop", "POP_2022", "pop_2022", "Pop_2022", "Population_2022"]),
        "pop2012": pick(["Total 2012", "2012 pop", "POP_2012", "Population_2012"]),
        "area": pick(["FinalArea", "SuitableAr", "Amwf15co", "ArMWF1500", "AreaMWaFo", "Total_Area"]),
        "qli": pick(["QLI"]),
        "cbr": pick(["Crude Birth Rate 2024", "CBR_2024", "CBR"]),
        "cdr": pick(["Crude Death Rate 2024", "CDR_2024", "CDR"]),
    }

def center_of_bounds(gdf: gpd.GeoDataFrame):
    minx, miny, maxx, maxy = gdf.total_bounds
    return [(miny + maxy) / 2, (minx + maxx) / 2]

def geom_bounds(geom):
    try:
        minx, miny, maxx, maxy = geom.bounds
        return [[miny, minx], [maxy, maxx]]
    except Exception:
        return None

def sector_density(txt, rural, estate, urban) -> float:
    t = str(txt).lower()
    if "urban" in t:
        return float(urban)
    if "estate" in t:
        return float(estate)
    return float(rural)

def clean_sector(txt) -> str:
    t = str(txt).lower()
    if "urban" in t: return "Urban"
    if "estate" in t: return "Estate"
    return "Rural"

# ---------------- Data loading (cached) ----------------
@st.cache_data(show_spinner=False)
def load_gnd_full() -> gpd.GeoDataFrame:
    if os.path.exists(pth("All.geojson")):
        g = gpd.read_file(pth("All.geojson"))
    elif os.path.exists(pth("All.shp")):
        g = gpd.read_file(pth("All.shp"))
    else:
        raise FileNotFoundError("Put All.geojson (preferred) OR All.shp in the same folder as this app.")
    if g.crs is None:
        g = g.set_crs(4326, allow_override=True)
    else:
        g = g.to_crs(4326)
    return g

@st.cache_data(show_spinner=False)
def load_dist_xlsx() -> pd.DataFrame:
    fp = pth("all_with_QLI.xlsx")
    return pd.read_excel(fp) if os.path.exists(fp) else pd.DataFrame()

def merge_district(gnd: gpd.GeoDataFrame, dist: pd.DataFrame) -> gpd.GeoDataFrame:
    if dist.empty:
        return gnd
    meta = infer_cols(gnd)
    lk = meta["district"]
    rk = None
    for c in ["District Code", "Dist_Code", "DIST_CODE", "DistrictCode"]:
        if c in dist.columns:
            rk = c
            break
    if not lk or lk not in gnd.columns or rk is None:
        return gnd
    g = gnd.copy()
    d = dist.copy()
    g[lk] = g[lk].astype(str).str.zfill(2)
    d[rk] = d[rk].astype(str).str.zfill(2)
    return g.merge(d, how="left", left_on=lk, right_on=rk)

@st.cache_data(show_spinner=False)
def simplify_for_map(gnd_full: gpd.GeoDataFrame, tol: float = 0.0015) -> gpd.GeoDataFrame:
    g = gnd_full.copy()
    g["geometry"] = g.geometry.simplify(tol, preserve_topology=True)
    return g

@st.cache_data(show_spinner=False)
def load_layer_shp(shp_name: str, simplify_tol: float = 0.0025) -> dict:
    shp_path = pth(shp_name)
    if not os.path.exists(shp_path):
        return {}

    g = gpd.read_file(shp_path)

    if g.crs is None:
        g = g.set_crs(4326, allow_override=True)
    else:
        g = g.to_crs(4326)

    g["geometry"] = g.geometry.simplify(
        simplify_tol, preserve_topology=True
    )

    return json.loads(g.to_json())

# ---------------- Sidebar controls ----------------
st.sidebar.markdown("## Model controls")
dens_rural = st.sidebar.slider("Rural density (pp/km²)", 50, 800, 120, 10)
dens_estate = st.sidebar.slider("Estate density (pp/km²)", 200, 4000, 1900, 50)
dens_urban = st.sidebar.slider("Urban density (pp/km²)", 500, 12000, 9000, 100)

st.sidebar.markdown("---")
st.sidebar.markdown("## System dynamics controls")
beta = st.sidebar.slider("Migration", 0.000, 0.050, 0.015, 0.001)
alpha = st.sidebar.slider("Overshoot", 0.000, 0.200, 0.080, 0.005)
cbr_def = st.sidebar.slider("Birth rate (CBR per 1,000)", 5.0, 35.0, 15.0, 0.5)
cdr_def = st.sidebar.slider("Death rate (CDR per 1,000)", 1.0, 20.0, 7.0, 0.5)
q_out = st.sidebar.slider("QLI", 0.0, 1.0, 0.50, 0.01)

with st.sidebar.expander("What is QLI?"):
    st.write(
        "**QLI** Qualiy of Life Index controls how strongly migration responds to QLI difference (pull vs push) based on the external and internal pressures such as Infrastructure, GDP, etc. "
    )

# ---------------- Load + prepare GND ----------------
gnd_full = load_gnd_full()
dist = load_dist_xlsx()
gnd_full = merge_district(gnd_full, dist)

meta = infer_cols(gnd_full)
name_col = meta["name"] or "GND_N"
if name_col not in gnd_full.columns:
    gnd_full[name_col] = gnd_full.index.astype(str)

area_col = meta["area"]
if not area_col or area_col not in gnd_full.columns:
    st.error("No suitable-area column found. Expected FinalArea / SuitableAr / Total_Area etc.")
    st.stop()

gnd_full[area_col] = to_num(gnd_full[area_col]).fillna(0).clip(lower=0)

sector_col = meta["sector"]
if sector_col and sector_col in gnd_full.columns:
    gnd_full["D_cap"] = gnd_full[sector_col].apply(lambda x: sector_density(x, dens_rural, dens_estate, dens_urban))
    gnd_full["SectorClean"] = gnd_full[sector_col].apply(clean_sector)
else:
    gnd_full["D_cap"] = float(dens_rural)
    gnd_full["SectorClean"] = "Rural"

gnd_full["Suitable_km2"] = gnd_full[area_col].astype(float)
gnd_full["K_static"] = gnd_full["Suitable_km2"] * gnd_full["D_cap"]

pop_col = meta["pop2024"] or meta["pop2022"] or meta["pop2012"]
gnd_full["P0_2024"] = to_num(gnd_full[pop_col]).round(0) if (pop_col and pop_col in gnd_full.columns) else np.nan

# QLI
if meta["qli"] and meta["qli"] in gnd_full.columns:
    q = to_num(gnd_full[meta["qli"]])
    if not q.dropna().empty and (q.max() > 1.2 or q.min() < -0.2):
        q = (q - q.min()) / (q.max() - q.min() + 1e-9)
    gnd_full["QLI_used"] = q
else:
    gnd_full["QLI_used"] = np.nan

# Birth/death rates
gnd_full["cbr_rate"] = (to_num(gnd_full[meta["cbr"]]) / 1000.0) if (meta["cbr"] and meta["cbr"] in gnd_full.columns) else float(cbr_def)/1000.0
gnd_full["cdr_rate"] = (to_num(gnd_full[meta["cdr"]]) / 1000.0) if (meta["cdr"] and meta["cdr"] in gnd_full.columns) else float(cdr_def)/1000.0

gnd_full["StressIndex"] = np.where(gnd_full["K_static"] > 0, gnd_full["P0_2024"] / gnd_full["K_static"], np.nan)
gnd_full["Gap"] = gnd_full["P0_2024"] - gnd_full["K_static"]
gnd_full["Stress_clip"] = np.clip(gnd_full["StressIndex"].replace([np.inf, -np.inf], np.nan).fillna(0), 0, 3)

# Map simplified for speed
@st.cache_data
def simplify_for_map(_gnd_full, tol=0.0015):
    g = _gnd_full.copy()
    g["geometry"] = g.geometry.simplify(tol, preserve_topology=True)
    return g
# Create simplified GeoDataFrame for fast map rendering
gnd_map = simplify_for_map(gnd_full, tol=0.0015)


# Precompute names for fast search
names_all_sorted = sorted(set(gnd_full[name_col].astype(str).fillna("").tolist()))

# ---------------- Header ----------------
st.markdown(
    """
<div style="padding:26px 34px;border-radius:22px;background:linear-gradient(135deg, rgba(30,80,160,0.40), rgba(10,25,50,0.90));
border:1px solid rgba(120,170,255,0.35);margin-bottom:18px;">
  <div style="font-size:13px;color:#cfe6ff;letter-spacing:0.5px;">Decision Support System · 2025–2050</div>
  <div style="font-size:42px;font-weight:800;color:#ffffff;margin:4px 0 6px 0;">Carrying Capacity Decision Support System</div>
  <div style="font-size:20px;font-weight:600;color:#eaf2ff;margin:0 0 10px 0;">Central Environmentally Sensitive Region – Sri Lanka</div>
  <div style="max-width:980px;font-size:15.5px;color:#eaf2ff;line-height:1.55;">
    Spatial capacity stress mapping and system-dynamics-based population futures (2025–2050) to support evidence-based regional planning.
  </div>
</div>
""",
    unsafe_allow_html=True,
)

tabs = st.tabs(["Overview", "Capacity Map", "Population Futures", "Environmental Layers", "Download Data", "Methods"])

# ---------------- Overview ----------------
with tabs[0]:
    st.markdown("## Overview")
    total_2024 = int(np.nan_to_num(gnd_full["P0_2024"]).sum())
    exceed_pct = float((gnd_full["StressIndex"] > 1).mean() * 100)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("GNDs analysed", f"{len(gnd_full):,}")
    c2.metric("Total population (2024)", f"{total_2024:,}")
    c3.metric("Mean stress (P/K)", f"{np.nanmean(gnd_full['StressIndex']):.2f}")
    c4.metric("GNDs exceeding capacity", f"{exceed_pct:.1f}%")

# ---------------- Capacity Map ----------------
with tabs[1]:
    st.markdown("## Capacity stress map (GND)")
    left, right = st.columns([1.05, 2.2], gap="large")

    with left:
        q = st.text_input("Search GND name (type 2+ letters for fast search)", value="")
        if q and len(q.strip()) >= 2:
            ql = q.strip().lower()
            filtered = [n for n in names_all_sorted if ql in n.lower()][:250]
        else:
            filtered = names_all_sorted[:250]
        if not filtered:
            st.warning("No matches. Try a different spelling.")
            filtered = names_all_sorted[:250]
        sel = st.selectbox("Select GND (matching your search)", filtered)
        st.caption("Fast mode: max 250 matches shown to keep the app quick.")

    m = folium.Map(location=center_of_bounds(gnd_map), zoom_start=8, tiles=None, control_scale=True)
    folium.TileLayer("cartodbpositron", name="Light basemap", control=False).add_to(m)

    def stress_style(feat):
        v = feat["properties"].get("Stress_clip", 0.0)
        fill = "#2ecc71" if v <= 0.8 else ("#f1c40f" if v <= 1.0 else ("#e67e22" if v <= 1.5 else "#e74c3c"))
        return {"fillColor": fill, "color": "#1f2d3d", "weight": 0.6, "fillOpacity": 0.72}

    g_show = gnd_map[[name_col, "SectorClean", "P0_2024", "K_static", "Gap", "StressIndex", "Stress_clip", "geometry"]].copy()
    folium.GeoJson(
        json.loads(g_show.to_json()),
        name="Capacity stress (P/K)",
        style_function=stress_style,
        tooltip=folium.GeoJsonTooltip(
            fields=[name_col, "SectorClean", "P0_2024", "K_static", "Gap", "StressIndex"],
            aliases=["GND", "Sector", "Pop (2024)", "Capacity K", "Gap (P-K)", "Stress (P/K)"],
            sticky=False,
        ),
        highlight_function=lambda x: {"weight": 2.0, "color": "#ffffff", "fillOpacity": 0.80},
    ).add_to(m)

    # Selected highlight (BLUE) + zoom (use full geometry for correct bounds)
    sel_rows = gnd_full[gnd_full[name_col].astype(str) == str(sel)]
    if not sel_rows.empty:
        geom = sel_rows.iloc[0].geometry
        if geom is not None and not geom.is_empty:
            folium.GeoJson(
                json.loads(gpd.GeoSeries([geom], crs=4326).to_json()),
                name="Selected GND",
                style_function=lambda x: {"fillColor": "#2d89ef", "color": "#2d89ef", "weight": 3.2, "fillOpacity": 0.18},
            ).add_to(m)
            b = geom_bounds(geom)
            if b:
                m.fit_bounds(b, padding=(12, 12))

    folium.LayerControl(collapsed=False).add_to(m)

    with right:
        st_folium(m, height=650, use_container_width=True)

# ---------------- Population Futures ----------------
def simulate_one(row, years, scen, q_out, beta, alpha):
    P0 = float(row.get("P0_2024", 0) or 0)
    K0 = float(row.get("K_static", 1) or 1)
    Q_in = float(row.get("QLI_used", np.nan))
    if not np.isfinite(Q_in): Q_in = 0.5
    cbr = float(row.get("cbr_rate", 0.015))
    cdr = float(row.get("cdr_rate", 0.007))

    r = 0.015
    P = [P0]
    for _ in years[1:]:
        p = P[-1]
        P.append(max(p + r * p * (1 - p / max(K0, 1e-9)), 0))
    out = {"Verhulst": np.array(P), "K_static": np.full_like(years, K0, dtype=float)}

    for sname, pars in scen.items():
        kp, kd = float(pars["k_policy"]), float(pars["k_degrade"])
        cbrm, cdrm = float(pars["cbr_mult"]), float(pars["cdr_mult"])
        Kt = np.array([K0 * (1 + kp) * ((1 - kd) ** int(y - years[0])) for y in years], dtype=float)

        P = [P0]
        for i in range(1, len(years)):
            p = float(P[-1])
            births = (cbr * cbrm) * p
            deaths = (cdr * cdrm) * p
            netmig = float(beta) * p * (Q_in - float(q_out))

            k_now = max(float(Kt[i - 1]), 1e-9)
            overshoot = max(0.0, (p - k_now) / k_now)
            penalty = float(alpha) * p * overshoot

            P.append(max(p + births - deaths + netmig - penalty, 0))

        out[f"SD_{sname}"] = np.array(P)
        out[f"Kt_{sname}"] = Kt
    return out

with tabs[2]:
    st.markdown("## Population futures (2025–2050)")
    left, right = st.columns([1.05, 2.2], gap="large")

    with left:
        q = st.text_input("Search GND for chart (2+ letters)", value="", key="chart_q")
        if q and len(q.strip()) >= 2:
            ql = q.strip().lower()
            filt = [n for n in names_all_sorted if ql in n.lower()][:250]
        else:
            filt = names_all_sorted[:250]
        if not filt: filt = names_all_sorted[:250]
        selg = st.selectbox("Select GND", filt, key="chart_sel")

    row = gnd_full[gnd_full[name_col].astype(str) == str(selg)].iloc[0]
    years = np.arange(2025, 2051, dtype=int)

    scen = {
        "BAU": {"k_policy": 0.08, "k_degrade": 0.004, "cbr_mult": 1.00, "cdr_mult": 1.00},
        "HIGH": {"k_policy": 0.05, "k_degrade": 0.002, "cbr_mult": 1.10, "cdr_mult": 0.95},
        "LOW": {"k_policy": -0.05, "k_degrade": 0.012, "cbr_mult": 0.90, "cdr_mult": 1.05},
        "BALANCED": {"k_policy": 0.10, "k_degrade": 0.005, "cbr_mult": 1.00, "cdr_mult": 1.00},
    }
    sim = simulate_one(row, years, scen, q_out, beta, alpha)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=years, y=np.round(sim["Verhulst"], 0), mode="lines", name="Verhulst Population (static K)", line=dict(width=4)))
    fig.add_trace(go.Scatter(x=years, y=np.round(sim["K_static"], 0), mode="lines", name="Static K (Verhulst)", line=dict(dash="dash", width=2)))
    for s in ["BAU", "HIGH", "LOW", "BALANCED"]:
        fig.add_trace(go.Scatter(x=years, y=np.round(sim[f"SD_{s}"], 0), mode="lines+markers", name=f"SD Population – {s}"))
        fig.add_trace(go.Scatter(x=years, y=np.round(sim[f"Kt_{s}"], 0), mode="lines", name=f"K(t) – {s}", line=dict(dash="dot"), opacity=0.55))
    fig.update_layout(height=650, template="plotly_dark",
                      title=f"{selg} – Verhulst vs System Dynamics with Dynamic Carrying Capacity",
                      xaxis_title="Year", yaxis_title="Population (persons)",
                      legend=dict(orientation="h", y=-0.25))
    with right:
        st.plotly_chart(fig, use_container_width=True)

# ---------------- Environmental Layers + SD Model ----------------
with tabs[3]:
    st.markdown("## Environmental layers")

    colA, colB = st.columns([1.1, 1.9], gap="large")

    layer_files = [
        ("Forest cover", "Forest Cover.shp", "#1b9e77"),
        ("Water bodies", "Water Bodies.shp", "#1f78b4"),
        ("Wildlife conservation area", "Wildlife Conservation Area.shp", "#6a3d9a"),
        ("Area above 5000 feet", "Area Above 5000 feet.shp", "#a6611a"),
        ("Low risk areas to disasters", "Low Risk Areas to Disasters.shp", "#ffd92f"),
    ]

    # ---------------- LEFT: CONTROLS + SD IMAGE ----------------
    with colA:
        st.markdown("### Layer controls")
        on = {}

        for label, f, _ in layer_files:
            exists = os.path.exists(pth(f))
            on[f] = st.checkbox(
                label + (" (missing)" if not exists else ""),
                value=False,
                disabled=not exists
            )

        st.markdown("---")
        st.markdown("### System dynamics model")

        if os.path.exists(pth("sd_model.png")):
            st.image(pth("sd_model.png"), use_container_width=True)
        else:
            st.info(
                "Optional: save your system dynamics diagram as "
                "**sd_model.png** in this folder to display it here."
            )

    # ---------------- RIGHT: MAP ----------------
    with colB:
        m2 = folium.Map(
            location=center_of_bounds(gnd_map),
            zoom_start=8,
            tiles=None,
            control_scale=True
        )

        folium.TileLayer(
            "cartodbpositron",
            name="Light basemap",
            control=False
        ).add_to(m2)

        # GND outline for spatial context
        folium.GeoJson(
            json.loads(gnd_map[[name_col, "geometry"]].to_json()),
            name="GND coverage",
            style_function=lambda x: {
                "fillColor": "#00000000",
                "color": "#475569",
                "weight": 0.4,
                "fillOpacity": 0.0,
            },
        ).add_to(m2)

        # Environmental layers
        for label, f, color in layer_files:
            if on.get(f):
                gj = load_layer_shp(f)
                if gj:
                    folium.GeoJson(
                        gj,
                        name=label,
                        style_function=lambda x, c=color: {
                            "fillColor": c,
                            "color": c,
                            "weight": 1.2,
                            "fillOpacity": 0.35,
                        },
                    ).add_to(m2)

        folium.LayerControl(collapsed=False).add_to(m2)

        st_folium(m2, height=650, use_container_width=True)


# ---------------- Download Data ----------------
with tabs[4]:
    st.markdown("## Download data")
    out = gnd_full[[name_col, "SectorClean", "Suitable_km2", "P0_2024", "K_static", "Gap", "StressIndex", "QLI_used"]].rename(
        columns={name_col:"GND","P0_2024":"Pop_2024","K_static":"Capacity_static","Gap":"Gap_P_minus_K","StressIndex":"Stress_P_over_K","QLI_used":"QLI"}
    )
    st.dataframe(out, use_container_width=True, height=520)
    st.download_button("Download summary CSV", out.to_csv(index=False).encode("utf-8"),
                       file_name="gnd_capacity_summary.csv", mime="text/csv")
    out_gj = gnd_full[[name_col, "SectorClean", "Suitable_km2", "P0_2024", "K_static", "Gap", "StressIndex", "QLI_used", "geometry"]].copy()
    out_gj = out_gj.rename(columns={name_col:"GND"})
    st.download_button("Download summary GeoJSON", out_gj.to_json().encode("utf-8"),
                       file_name="gnd_capacity_summary.geojson", mime="application/geo+json")

# ---------------- Methods ----------------
with tabs[5]:
    st.markdown("## Methods")
    st.markdown(
        """
- **Suitable area (km²):** your exclusion workflow output (forest, water, altitude, conservation, hazards, etc.).
- **Static carrying capacity (K):** suitable area × sector density (rural/estate/urban).
- **Capacity stress:** P/K and P−K using baseline population (2024 preferred).
- **System dynamics (2025–2050):** births + deaths + migration (QLI pull) with overshoot penalty (α) and dynamic K(t).
- **Environmental layers:** optional GeoJSON overlays toggled on/off.
"""
    )
