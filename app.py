from pathlib import Path
import numpy as np, pandas as pd
import plotly.express as px, plotly.graph_objects as go
import streamlit as st

# ── Config ──────────────────────────────────────────────────────
st.set_page_config(page_title="Smartwatch Data Analysis", page_icon="⌚",
                   layout="wide", initial_sidebar_state="expanded")

DATA_FILE = Path("unclean_smartwatch_health_data.csv")
NUM_COLS = ["Heart Rate (BPM)", "Blood Oxygen Level (%)",
            "Step Count", "Sleep Duration (hours)", "Stress Level"]
PAL = ["#6366f1", "#ec4899", "#10b981", "#f59e0b", "#3b82f6", "#f97316"]

# ── Dark theme CSS ──────────────────────────────────────────────
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
html,body,[class*="st-"]{font-family:'Outfit',sans-serif}
.stApp{background:linear-gradient(135deg,#0a0a1a,#1a1a2e,#111122)}
section[data-testid="stSidebar"]{background:#0a0a1a;border-right:1px solid rgba(255,255,255,0.05)}
div[data-testid="stMetric"]{background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.07);
  border-radius:16px;padding:20px 24px;transition:all 0.3s cubic-bezier(0.4,0,0.2,1);backdrop-filter:blur(10px)}
div[data-testid="stMetric"]:hover{transform:translateY(-4px) scale(1.02);box-shadow:0 8px 30px rgba(99,102,241,.2);
  border-color:rgba(99,102,241,0.5);background:rgba(255,255,255,.05)}
div[data-testid="stMetric"] label{color:#818cf8!important;font-weight:600!important;
  text-transform:uppercase;letter-spacing:1px;font-size:.75rem!important}
div[data-testid="stMetric"] [data-testid="stMetricValue"]{color:#f8fafc!important;
  font-weight:700!important;font-size:2rem!important;letter-spacing:-0.5px}
h1{color:#f8fafc!important} h2,h3{color:#e2e8f0!important;font-weight:600}
.stButton>button{background:linear-gradient(135deg,#6366f1,#8b5cf6);color:#fff!important;
  border:none;border-radius:12px;font-weight:600;padding:0.6rem 1.2rem;transition:0.3s}
.stButton>button:hover{transform:translateY(-2px);box-shadow:0 6px 20px rgba(99,102,241,.4)}
#MainMenu,footer{visibility:hidden}
</style>""", unsafe_allow_html=True)

# ── Data loading & cleaning ─────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    if not DATA_FILE.exists():
        st.error(f"Dataset **{DATA_FILE}** not found."); st.stop()
    df = pd.read_csv(DATA_FILE).drop_duplicates()
    df.replace(["ERROR","error","Error","N/A","n/a","#N/A",""], np.nan, inplace=True)
    for c in NUM_COLS:
        if c in df.columns: df[c] = pd.to_numeric(df[c], errors="coerce")
    if "Activity Level" in df.columns:
        df["Activity Level"] = (df["Activity Level"].astype(str).str.replace("_"," ",regex=False)
            .str.strip().replace({"Actve":"Active","Seddentary":"Sedentary","nan":np.nan}))
    clips = {"Heart Rate (BPM)":(30,220),"Blood Oxygen Level (%)":(70,100),
             "Step Count":(0,50000),"Sleep Duration (hours)":(0,24),"Stress Level":(1,10)}
    for c,(lo,hi) in clips.items():
        if c in df.columns: df.loc[~df[c].between(lo,hi), c] = np.nan
    num = df.select_dtypes(include=np.number).columns
    df[num] = df[num].fillna(df[num].median())
    for c in df.select_dtypes(include=["object","category"]).columns:
        m = df[c].mode(dropna=True)
        df[c].fillna(m.iloc[0] if len(m) else "Unknown", inplace=True)
    return df

def _fig(fig, h=420):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Outfit", color="#cbd5e1"),
        height=h, margin=dict(l=40, r=30, t=60, b=40),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="rgba(15,15,25,0.9)", font_family="Outfit"))
    fig.update_xaxes(gridcolor="rgba(255,255,255,.04)", zerolinecolor="rgba(255,255,255,.06)",
                     tickfont=dict(color="#94a3b8"))
    fig.update_yaxes(gridcolor="rgba(255,255,255,.04)", zerolinecolor="rgba(255,255,255,.06)",
                     tickfont=dict(color="#94a3b8"))
    return fig

# ── Sidebar filters ─────────────────────────────────────────────
def sidebar(df):
    with st.sidebar:
        st.markdown("## ⌚ Smartwatch Filters")
        st.markdown("<br>", unsafe_allow_html=True)
        acts = sorted(df["Activity Level"].dropna().unique())
        sel = st.multiselect("Activity Level", acts, default=acts)
        hr = st.slider("Heart Rate (BPM)", float(df["Heart Rate (BPM)"].min()),
                        float(df["Heart Rate (BPM)"].max()),
                        (float(df["Heart Rate (BPM)"].min()), float(df["Heart Rate (BPM)"].max())))
        sl = st.slider("Stress Level (1–10)", int(df["Stress Level"].min()),
                        int(df["Stress Level"].max()),
                        (int(df["Stress Level"].min()), int(df["Stress Level"].max())))
        st.markdown("<br><hr style='border-color:rgba(255,255,255,0.1)'><br>", unsafe_allow_html=True)
        st.caption(f"Filtered Records: **{len(df):,}**")
    return df[df["Activity Level"].isin(sel) & df["Heart Rate (BPM)"].between(*hr)
              & df["Stress Level"].between(*sl)].copy()

# ── Main dashboard ──────────────────────────────────────────────
def main():
    st.markdown("""<div style="text-align:center;padding:24px 0 16px">
        <h1 style="font-size:2.8rem;font-weight:800;letter-spacing:-1px;
        background:linear-gradient(to right,#818cf8,#ec4899,#f59e0b);
        -webkit-background-clip:text;-webkit-text-fill-color:transparent">
        ⌚ Smartwatch Data Analysis</h1>
        <p style="color:#94a3b8;margin-top:-10px;font-size:1.1rem;font-weight:300">
        Exploring Health & Fitness Metrics from Wearable Devices</p>
        </div>""", unsafe_allow_html=True)

    with st.spinner("Loading smartwatch data…"):
        raw = load_data()
    df = sidebar(raw)
    if df.empty:
        st.warning("No data matches the selected filters.", icon="📡"); st.stop()

    # ── KPI row ────────────────────────────────────────────────
    st.markdown("### 📟 Key Smartwatch Metrics")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Avg Heart Rate", f"{df['Heart Rate (BPM)'].mean():.1f} BPM")
    c2.metric("Avg SpO₂", f"{df['Blood Oxygen Level (%)'].mean():.1f}%")
    c3.metric("Avg Sleep", f"{df['Sleep Duration (hours)'].mean():.1f} hrs")
    c4.metric("Avg Steps", f"{df['Step Count'].mean():,.0f}")
    c5.metric("Avg Stress", f"{df['Stress Level'].mean():.1f} / 10")
    st.markdown("<br>", unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════════
    # ROW 1 — Activity split + Heart rate by activity (Donut + Violin)
    # ════════════════════════════════════════════════════════════
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("##### 🏃 Activity Level Distribution")
        ct = df["Activity Level"].value_counts().reset_index()
        ct.columns = ["Activity Level", "Count"]
        fig = px.pie(ct, names="Activity Level", values="Count",
                     color_discrete_sequence=PAL, hole=0.55)
        fig.update_traces(textposition="outside", textinfo="percent+label",
                          marker=dict(line=dict(color="#0f0c29", width=2)))
        fig.update_layout(showlegend=False,
            annotations=[dict(text=f"{len(df):,}<br>records", x=0.5, y=0.5,
                         font_size=17, showarrow=False, font_color="#e2e8f0")])
        st.plotly_chart(_fig(fig, 390), use_container_width=True)

    with col2:
        st.markdown("##### ❤️ Heart Rate by Activity Level")
        fig = px.violin(df, x="Activity Level", y="Heart Rate (BPM)",
                        color="Activity Level", color_discrete_sequence=PAL,
                        box=True, points=False)
        fig.update_traces(meanline_visible=True, opacity=0.85)
        fig.update_layout(showlegend=False, yaxis_title="Heart Rate (BPM)")
        st.plotly_chart(_fig(fig, 390), use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════════
    # ROW 2 — Steps vs Heart Rate + Sleep violin (Scatter + Violin)
    # ════════════════════════════════════════════════════════════
    col3, col4 = st.columns(2)

    with col3:
        st.markdown("##### 🚶 Step Count vs Heart Rate")
        fig = px.scatter(df.sample(min(2000, len(df)), random_state=42),
                         x="Step Count", y="Heart Rate (BPM)",
                         color="Activity Level", color_discrete_sequence=PAL,
                         opacity=0.55)
        fig.update_traces(marker=dict(size=4))
        fig.update_layout(xaxis_title="Daily Step Count", yaxis_title="Heart Rate (BPM)")
        st.plotly_chart(_fig(fig, 390), use_container_width=True)

    with col4:
        st.markdown("##### 🛌 Sleep Duration by Activity Level")
        fig = px.violin(df, x="Activity Level", y="Sleep Duration (hours)",
                        color="Activity Level", color_discrete_sequence=PAL,
                        box=True, points=False)
        fig.update_traces(meanline_visible=True, opacity=0.85)
        fig.update_layout(showlegend=False, yaxis_title="Sleep Duration (hours)")
        st.plotly_chart(_fig(fig, 390), use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════════
    # ROW 3 — Stress frequency + SpO2 box plot (Bar + Box)
    # ════════════════════════════════════════════════════════════
    col5, col6 = st.columns(2)

    with col5:
        st.markdown("##### 🧠 Stress Level Frequency")
        stress_ct = df["Stress Level"].value_counts().sort_index().reset_index()
        stress_ct.columns = ["Stress Level", "Count"]
        fig = px.bar(stress_ct, x="Stress Level", y="Count",
                     color="Count", color_continuous_scale=["#6366f1", "#ec4899"],
                     text_auto=True)
        fig.update_traces(marker_line_width=0, textposition="outside")
        fig.update_layout(coloraxis_showscale=False,
                          xaxis=dict(dtick=1, title="Stress Level (1–10)"),
                          yaxis_title="Number of Readings")
        st.plotly_chart(_fig(fig, 390), use_container_width=True)

    with col6:
        st.markdown("##### 🩸 Blood Oxygen (SpO₂) by Activity Level")
        fig = px.box(df, x="Activity Level", y="Blood Oxygen Level (%)",
                     color="Activity Level", color_discrete_sequence=PAL)
        fig.update_layout(showlegend=False, yaxis_title="Blood Oxygen (%)")
        st.plotly_chart(_fig(fig, 390), use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════════
    # ROW 4 — Correlation heatmap + Health risk bar (Heatmap + H-Bar)
    # ════════════════════════════════════════════════════════════
    col7, col8 = st.columns(2)

    with col7:
        st.markdown("##### 🔗 Metric Correlation Heatmap")
        corr = df[NUM_COLS].corr().round(2)
        labels = [c.split(" (")[0].replace("Blood Oxygen Level","SpO₂")
                  .replace("Sleep Duration","Sleep").replace("Step ","") for c in NUM_COLS]
        fig = px.imshow(corr, text_auto=".2f", x=labels, y=labels,
                        color_continuous_scale="Purples", aspect="auto")
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(_fig(fig, 390), use_container_width=True)

    with col8:
        st.markdown("##### 🏥 Health Risk Assessment")
        tmp = df.copy()
        tmp["HR Risk"] = np.where(tmp["Heart Rate (BPM)"] > 100, 2,
                         np.where(tmp["Heart Rate (BPM)"] < 50, 2, 0))
        tmp["O₂ Risk"] = np.where(tmp["Blood Oxygen Level (%)"] < 90, 3,
                         np.where(tmp["Blood Oxygen Level (%)"] < 95, 1, 0))
        tmp["Sleep Risk"] = np.where(tmp["Sleep Duration (hours)"] < 6, 2,
                            np.where(tmp["Sleep Duration (hours)"] > 10, 1, 0))
        tmp["Stress Risk"] = np.where(tmp["Stress Level"] >= 9, 3,
                             np.where(tmp["Stress Level"] >= 7, 1, 0))
        tmp["Activity Risk"] = np.where(
            (tmp["Activity Level"] == "Sedentary") & (tmp["Step Count"] < 3000), 2, 0)
        tmp["Score"] = tmp[["HR Risk","O₂ Risk","Sleep Risk","Stress Risk","Activity Risk"]].sum(axis=1)
        tmp["Risk"] = pd.cut(tmp["Score"], bins=[-1, 2, 5, 100],
                             labels=["Low Risk", "Moderate Risk", "High Risk"])
        rc = tmp["Risk"].value_counts().reset_index()
        rc.columns = ["Risk Category", "Count"]
        fig = px.bar(rc, y="Risk Category", x="Count", orientation="h",
                     color="Risk Category",
                     color_discrete_map={"Low Risk": "#10b981",
                                         "Moderate Risk": "#f59e0b",
                                         "High Risk": "#ec4899"},
                     text_auto=True)
        fig.update_traces(textposition="outside", marker_line_width=0)
        fig.update_layout(showlegend=False, xaxis_title="Number of Records",
                          yaxis_title="")
        st.plotly_chart(_fig(fig, 390), use_container_width=True)

if __name__ == "__main__":
    main()
