import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="AI Log Anomaly Dashboard", layout="wide")

# ---------------- PREMIUM DARK UI STYLES ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;500;600;700;800&family=JetBrains+Mono:wght@300;400;500&display=swap');

/* ── Reset & Root ── */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

:root {
    --bg:        #080a0f;
    --surface:   #0e1117;
    --panel:     #13161e;
    --border:    #1e2330;
    --accent:    #00e5ff;
    --accent2:   #ff3d6b;
    --accent3:   #7c6dfa;
    --text:      #e8ecf4;
    --muted:     #5a6480;
    --success:   #00c97d;
    --warn:      #ffb830;
    --font-head: 'Syne', sans-serif;
    --font-mono: 'JetBrains Mono', monospace;
}

/* ── Global App Background ── */
.stApp {
    background: var(--bg) !important;
    font-family: var(--font-mono) !important;
    color: var(--text) !important;
}

/* Noise texture overlay */
.stApp::before {
    content: '';
    position: fixed;
    inset: 0;
    background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 256 256' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='noise'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='4' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23noise)' opacity='0.03'/%3E%3C/svg%3E");
    pointer-events: none;
    z-index: 0;
    opacity: 0.4;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--panel) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * {
    color: var(--text) !important;
    font-family: var(--font-mono) !important;
}
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stCheckbox label {
    font-size: 11px !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
    color: var(--muted) !important;
}
[data-testid="stSidebar"] select,
[data-testid="stSidebar"] .stSelectbox > div > div {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 4px !important;
    color: var(--text) !important;
}
[data-testid="stSidebar"] h1 {
    font-family: var(--font-head) !important;
    font-size: 13px !important;
    letter-spacing: 0.2em !important;
    text-transform: uppercase !important;
    color: var(--muted) !important;
    padding-bottom: 12px !important;
    border-bottom: 1px solid var(--border) !important;
    margin-bottom: 20px !important;
}

/* ── Main Content Area ── */
.main .block-container {
    padding: 2.5rem 2.5rem 4rem !important;
    max-width: 1400px !important;
}

/* ── Typography ── */
h1, h2, h3 {
    font-family: var(--font-head) !important;
    color: var(--text) !important;
}

/* ── Custom Header Block ── */
.stMarkdown h1 {
    font-family: var(--font-head) !important;
    font-size: clamp(28px, 3vw, 42px) !important;
    font-weight: 800 !important;
    letter-spacing: -0.02em !important;
    color: var(--text) !important;
    line-height: 1.1 !important;
    margin-bottom: 4px !important;
}
.stMarkdown h3 {
    font-family: var(--font-mono) !important;
    font-size: 11px !important;
    font-weight: 400 !important;
    letter-spacing: 0.15em !important;
    text-transform: uppercase !important;
    color: var(--muted) !important;
    margin-top: 0 !important;
}
.stMarkdown h2 {
    font-family: var(--font-head) !important;
    font-size: 11px !important;
    font-weight: 600 !important;
    letter-spacing: 0.2em !important;
    text-transform: uppercase !important;
    color: var(--muted) !important;
    margin-bottom: 16px !important;
    margin-top: 32px !important;
}

/* Divider line after header */
.stMarkdown h1::after {
    content: '';
    display: block;
    width: 48px;
    height: 2px;
    background: linear-gradient(90deg, var(--accent), transparent);
    margin-top: 12px;
}

/* ── Subheaders ── */
.stSubheader, [data-testid="stHeading"] h3 {
    font-family: var(--font-head) !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    letter-spacing: 0.15em !important;
    text-transform: uppercase !important;
    color: var(--muted) !important;
    padding-top: 24px !important;
    margin-bottom: 12px !important;
}

/* ── Metric Cards ── */
[data-testid="stMetric"] {
    background: var(--panel) !important;
    border: 1px solid var(--border) !important;
    border-radius: 2px !important;
    padding: 24px 28px !important;
    position: relative !important;
    overflow: hidden !important;
    transition: border-color 0.2s ease !important;
}
[data-testid="stMetric"]::before {
    content: '';
    position: absolute;
    top: 0; left: 0;
    width: 2px; height: 100%;
    background: var(--accent);
}
[data-testid="stMetric"]:nth-child(2)::before { background: var(--accent2); }
[data-testid="stMetric"]:nth-child(3)::before { background: var(--accent3); }
[data-testid="stMetric"]:hover {
    border-color: var(--accent) !important;
}
[data-testid="stMetricLabel"] {
    font-family: var(--font-mono) !important;
    font-size: 10px !important;
    letter-spacing: 0.18em !important;
    text-transform: uppercase !important;
    color: var(--muted) !important;
}
[data-testid="stMetricValue"] {
    font-family: var(--font-head) !important;
    font-size: 36px !important;
    font-weight: 800 !important;
    color: var(--text) !important;
    line-height: 1.1 !important;
    letter-spacing: -0.02em !important;
}

/* ── Text Input ── */
.stTextInput input {
    background: var(--panel) !important;
    border: 1px solid var(--border) !important;
    border-radius: 2px !important;
    color: var(--text) !important;
    font-family: var(--font-mono) !important;
    font-size: 12px !important;
    padding: 10px 14px !important;
    transition: border-color 0.2s ease !important;
}
.stTextInput input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 1px var(--accent) !important;
    outline: none !important;
}
.stTextInput label {
    font-family: var(--font-mono) !important;
    font-size: 10px !important;
    letter-spacing: 0.15em !important;
    text-transform: uppercase !important;
    color: var(--muted) !important;
}

/* ── DataFrame / Table ── */
[data-testid="stDataFrame"], .stDataFrame {
    border: 1px solid var(--border) !important;
    border-radius: 2px !important;
    overflow: hidden !important;
}
[data-testid="stDataFrame"] table {
    background: var(--panel) !important;
    font-family: var(--font-mono) !important;
    font-size: 11px !important;
}
[data-testid="stDataFrame"] th {
    background: var(--surface) !important;
    color: var(--muted) !important;
    font-size: 9px !important;
    letter-spacing: 0.15em !important;
    text-transform: uppercase !important;
    border-bottom: 1px solid var(--border) !important;
    padding: 10px 12px !important;
}
[data-testid="stDataFrame"] td {
    color: var(--text) !important;
    border-bottom: 1px solid var(--border) !important;
    padding: 8px 12px !important;
}

/* ── Charts ── */
[data-testid="stArrowVegaLiteChart"],
[data-testid="stPyplotGlobalUse"] {
    background: var(--panel) !important;
    border: 1px solid var(--border) !important;
    border-radius: 2px !important;
    padding: 16px !important;
}

/* ── Line / Bar charts ── */
.stLineChart, .stBarChart {
    background: var(--panel) !important;
    border: 1px solid var(--border) !important;
    padding: 12px !important;
    border-radius: 2px !important;
}

/* ── Pyplot figure background ── */
.stPyplot > div {
    background: var(--panel) !important;
    border: 1px solid var(--border) !important;
    border-radius: 2px !important;
    padding: 8px !important;
}

/* ── Divider ── */
hr {
    border: none !important;
    border-top: 1px solid var(--border) !important;
    margin: 40px 0 20px !important;
}

/* ── Footer text ── */
.stMarkdown p {
    font-family: var(--font-mono) !important;
    font-size: 10px !important;
    color: var(--muted) !important;
    letter-spacing: 0.1em !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 4px; height: 4px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 2px; }
::-webkit-scrollbar-thumb:hover { background: var(--muted); }

/* ── Selectbox dropdowns ── */
.stSelectbox > div > div {
    background: var(--panel) !important;
    border: 1px solid var(--border) !important;
    border-radius: 2px !important;
    color: var(--text) !important;
    font-family: var(--font-mono) !important;
    font-size: 12px !important;
}
.stSelectbox label {
    font-family: var(--font-mono) !important;
    font-size: 10px !important;
    letter-spacing: 0.15em !important;
    text-transform: uppercase !important;
    color: var(--muted) !important;
}

/* ── Checkbox ── */
.stCheckbox label {
    font-family: var(--font-mono) !important;
    font-size: 11px !important;
    color: var(--text) !important;
}

/* ── Column containers gap ── */
[data-testid="column"] {
    gap: 12px !important;
}

/* ── Status badge for anomalies ── */
.anomaly-badge {
    display: inline-block;
    background: rgba(255, 61, 107, 0.12);
    color: var(--accent2);
    border: 1px solid rgba(255, 61, 107, 0.3);
    border-radius: 2px;
    font-size: 9px;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    padding: 2px 8px;
    font-family: var(--font-mono);
}
</style>
""", unsafe_allow_html=True)

# ── Matplotlib global dark theme ──
mpl.rcParams.update({
    "figure.facecolor":  "#0e1117",
    "axes.facecolor":    "#0e1117",
    "axes.edgecolor":    "#1e2330",
    "axes.labelcolor":   "#5a6480",
    "text.color":        "#e8ecf4",
    "xtick.color":       "#5a6480",
    "ytick.color":       "#5a6480",
    "grid.color":        "#1e2330",
    "grid.linestyle":    "--",
    "grid.alpha":        0.5,
    "font.family":       "monospace",
    "font.size":         9,
    "axes.titlesize":    10,
    "axes.titlecolor":   "#5a6480",
    "axes.titleweight":  "normal",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "patch.edgecolor":   "#0e1117",
})
PIE_COLORS  = ["#00e5ff", "#ff3d6b", "#7c6dfa", "#00c97d", "#ffb830"]
BAR_COLOR   = "#00e5ff"

# ============================================================
# ── HEADER ──
# ============================================================
st.markdown("#  AI Log Anomaly Detection System")
st.markdown("### Real-time Monitoring • Cost Analysis • Intelligent Detection")

# ============================================================
# ── LOAD DATA ──
# ============================================================
df = pd.read_csv("results.csv")

# ============================================================
# ── SIDEBAR CONTROLS ──
# ============================================================
st.sidebar.title("Controls")
severity_filter = st.sidebar.selectbox(
    "Filter by Severity",
    ["All", "High", "Medium", "Low"]
)
show_only_anomalies = st.sidebar.checkbox("Show only anomalies")

# ============================================================
# ── FILTERING ──
# ============================================================
filtered_df = df.copy()
if severity_filter != "All":
    filtered_df = filtered_df[filtered_df["Severity"] == severity_filter]
if show_only_anomalies:
    filtered_df = filtered_df[filtered_df["Predicted"] == 1]

# ============================================================
# ── SEARCH ──
# ============================================================
st.subheader("Search by BlockId")
search_id = st.text_input("Enter BlockId")
if search_id:
    filtered_df = filtered_df[filtered_df["BlockId"].astype(str).str.contains(search_id)]

# ============================================================
# ── KPI METRICS ──
# ============================================================
st.markdown("##  Key Metrics")
total_logs  = len(df)
anomalies   = df["Predicted"].sum()
cost_total  = int(df["Cost"].sum())

col1, col2, col3 = st.columns(3)
col1.metric("Total Logs",             total_logs)
col2.metric("Anomalies Detected",     anomalies)
col3.metric("Total Cost Impact (₹)",  cost_total)

# ============================================================
# ── SEVERITY PIE CHART ──
# ============================================================
st.subheader("Severity Breakdown")
fig, ax = plt.subplots(figsize=(5, 4))
counts = df["Severity"].value_counts()
wedges, texts, autotexts = ax.pie(
    counts,
    labels=counts.index,
    autopct="%1.1f%%",
    colors=PIE_COLORS[:len(counts)],
    startangle=140,
    wedgeprops=dict(linewidth=1.5, edgecolor="#080a0f"),
    pctdistance=0.78,
)
for t in texts:
    t.set(color="#5a6480", fontsize=8)
for at in autotexts:
    at.set(color="#e8ecf4", fontsize=8, fontweight="bold")
ax.set_ylabel("")
fig.tight_layout(pad=0.5)
st.pyplot(fig)

# ============================================================
# ── COST DISTRIBUTION ──
# ============================================================
st.subheader("Cost Distribution by Severity")
cost_data = df.groupby("Severity")["Cost"].sum()
st.bar_chart(cost_data)

# ============================================================
# ── ANOMALY TREND ──
# ============================================================
st.subheader("Anomaly Trend")
df["Index"] = range(len(df))
trend = df.groupby("Index")["Predicted"].sum()
st.line_chart(trend)

# ============================================================
# ── DATA TABLE WITH HIGHLIGHT ──
# ============================================================
st.subheader("Log Data")
def highlight(row):
    if row["Predicted"] == 1:
        return ['background-color: rgba(255,61,107,0.12); color: #ff3d6b'] * len(row)
    return ['color: #e8ecf4'] * len(row)

st.dataframe(filtered_df.style.apply(highlight, axis=1))

# ============================================================
# ── MODEL COMPARISON ──
# ============================================================
st.subheader("Model Comparison")
comparison = pd.read_csv("metrics.csv")
st.bar_chart(comparison.set_index("Model"))

# ============================================================
# ── FOOTER ──
# ============================================================
st.markdown("---")
st.markdown("Built using Streamlit • AI Log Anomaly Detection System")