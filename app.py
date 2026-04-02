import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os, warnings
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

warnings.filterwarnings("ignore")
np.random.seed(42)

st.set_page_config(
    page_title="ClinicalOps India",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
[data-testid="stSidebar"] { background: #0d1117; }
[data-testid="stSidebar"] * { color: #8b949e !important; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3, [data-testid="stSidebar"] strong { color: #f0f6fc !important; }
[data-testid="stMetricLabel"] p {
    font-size: 11px !important; font-weight: 600 !important;
    text-transform: uppercase; letter-spacing: 0.07em; color: #6b7280 !important;
}
[data-testid="stMetricValue"] { font-size: 26px !important; font-weight: 700 !important; }
div[data-testid="stTabs"] button { font-size: 13px; font-weight: 500; }
.stButton > button { border-radius: 8px; font-weight: 500; font-size: 13px; }
.stDownloadButton > button {
    border-radius: 8px; font-weight: 500;
    background: #1d4ed8 !important; color: white !important; border: none !important;
}
.section-title {
    font-size: 11px; font-weight: 600; text-transform: uppercase;
    letter-spacing: 0.08em; color: #9ca3af;
    margin: 0 0 10px; padding-bottom: 8px; border-bottom: 1px solid #f3f4f6;
}
</style>
""", unsafe_allow_html=True)

# ── Constants ──────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

SITES = [
    ("SITE001","AIIMS Delhi",           "Delhi",       "North India", "Dr. Sharma", 30),
    ("SITE002","KEM Hospital Mumbai",   "Mumbai",      "West India",  "Dr. Patil",  25),
    ("SITE003","Apollo Chennai",        "Chennai",     "South India", "Dr. Rajan",  20),
    ("SITE004","PGIMER Chandigarh",     "Chandigarh",  "North India", "Dr. Mehta",  15),
    ("SITE005","Manipal Bengaluru",     "Bengaluru",   "South India", "Dr. Nair",   22),
]
SITE_NAME   = {s[0]: s[1] for s in SITES}
SITE_CITY   = {s[0]: s[2] for s in SITES}
SITE_TARGET = {s[0]: s[5] for s in SITES}

C = dict(blue="#3b82f6", green="#10b981", amber="#f59e0b",
         red="#ef4444", purple="#8b5cf6", teal="#14b8a6")

PLOT_BASE = dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter,sans-serif", size=12, color="#374151"),
    margin=dict(t=24, b=24, l=8, r=8),
)

FEATURES = [
    "MissedVisits","CompletedVisits","AvgMedAdherence","DiaryMissingCount",
    "AE_Count","SiteDataQualityScore","AgeBucket_Num","Sex_Num","MissedVisitRate",
]

def clean_fig(fig, h=300):
    fig.update_layout(height=h, **PLOT_BASE,
                      xaxis=dict(gridcolor="#f3f4f6", zerolinecolor="#e5e7eb"),
                      yaxis=dict(gridcolor="#f3f4f6", zerolinecolor="#e5e7eb"))
    return fig

def sec(title):
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)

# ── Data loading ───────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_csvs():
    try:
        pat = pd.read_csv(os.path.join(DATA_DIR, "dim_patient.csv"))
        vis = pd.read_csv(os.path.join(DATA_DIR, "fact_visits.csv"))
        scr = pd.read_csv(os.path.join(DATA_DIR, "fact_screening_enrollment.csv"))
        dq  = pd.read_csv(os.path.join(DATA_DIR, "fact_data_quality.csv"))
        pat["EnrollmentDate"] = pd.to_datetime(pat["EnrollmentDate"])
        vis["ScheduledDate"]  = pd.to_datetime(vis["ScheduledDate"])
        for df in [pat, vis, scr, dq]:
            if "SiteName" not in df.columns:
                df["SiteName"] = df["SiteID"].map(SITE_NAME).fillna("Unknown")
            if "City" not in df.columns:
                df["City"] = df["SiteID"].map(SITE_CITY).fillna("Unknown")
        return pat, vis, scr, dq, True
    except Exception as e:
        return None, None, None, None, False

@st.cache_data(show_spinner=False)
def gen_data():
    np.random.seed(42)
    ids = [s[0] for s in SITES]; wts = [0.30,0.25,0.20,0.12,0.13]
    n = 150; pats = []
    for i in range(1, n+1):
        sid = np.random.choice(ids, p=wts)
        en  = pd.Timestamp("2024-02-01") + pd.Timedelta(days=int(np.random.randint(0,180)))
        rf  = np.random.choice([0,1], p=[0.12,0.88])
        pats.append({
            "PatientPK":f"PAT{i:04d}", "Sex":np.random.choice(["M","F"],p=[0.52,0.48]),
            "AgeBucket":np.random.choice(["18-30","31-45","46-60","60+"],p=[0.15,0.35,0.35,0.15]),
            "EnrollmentDate":en,
            "RandomizationDate":en+pd.Timedelta(days=int(np.random.randint(3,14))) if rf else None,
            "SiteID":sid, "SiteName":SITE_NAME[sid], "City":SITE_CITY[sid],
        })
    pat = pd.DataFrame(pats)
    vnms = ["Screening","Baseline","Week 2","Week 4","Week 8","Week 12","Week 16","EOS"]
    vrows = []
    for _, p in pat.iterrows():
        base = pd.Timestamp(p.EnrollmentDate)
        for j, vn in enumerate(vnms):
            sched = base + pd.Timedelta(days=j*14)
            miss  = np.random.random() < (0.04+j*0.02)
            stat  = "Missed" if miss else np.random.choice(["Completed","Rescheduled"],p=[0.92,0.08])
            med   = round(np.random.uniform(60,100),1) if stat=="Completed" else round(np.random.uniform(0,60),1)
            vrows.append({"PatientPK":p.PatientPK,"SiteID":p.SiteID,"SiteName":p.SiteName,
                          "City":p.City,"VisitName":vn,"ScheduledDate":sched,"VisitStatus":stat,
                          "MedicationTakenPercent":med,
                          "eDiarySubmitted":"Y" if (stat=="Completed" and np.random.random()>0.15) else "N",
                          "AE_Reported":int(np.random.random()<0.12)})
    vis = pd.DataFrame(vrows)
    reasons = ["Exclusion criterion","Prior medication","Age out of range","Consent withdrawn","Lab values"]
    sc = []
    for _ in range(200):
        sid = np.random.choice(ids, p=wts)
        res = np.random.choice(["Passed","Failed"],p=[0.72,0.28])
        sc.append({"PatientPK":f"PAT{np.random.randint(1,n+1):04d}",
                   "SiteID":sid,"SiteName":SITE_NAME[sid],"City":SITE_CITY[sid],
                   "ScreeningDate":pd.Timestamp("2024-01-15")+pd.Timedelta(days=int(np.random.randint(0,200))),
                   "ScreenResult":res,"ReasonForFailure":np.random.choice(reasons) if res=="Failed" else ""})
    scr = pd.DataFrame(sc)
    dqr = []
    for sid in ids:
        for d in range(180):
            dqr.append({"SiteID":sid,"SiteName":SITE_NAME[sid],"City":SITE_CITY[sid],
                        "Date":pd.Timestamp("2024-01-15")+pd.Timedelta(days=d),
                        "QueryCount":np.random.randint(0,15),"QueriesOpen":np.random.randint(0,8),
                        "DataCompletenessPct":round(np.random.uniform(75,100),1),
                        "TimelinessScore":round(np.random.uniform(70,100),1)})
    dq = pd.DataFrame(dqr)
    return pat, vis, scr, dq

def build_features(pat, vis, dq):
    age_map = {"18-30":1,"31-45":2,"46-60":3,"60+":4}
    rows = []
    for _, p in pat.iterrows():
        pid = p.PatientPK; sid = p.SiteID
        pv  = vis[vis.PatientPK==pid]
        sdq = dq[dq.SiteID==sid]
        missed = int((pv.VisitStatus=="Missed").sum()); total = len(pv)
        comp   = int((pv.VisitStatus=="Completed").sum())
        cpv    = pv[pv.VisitStatus=="Completed"]
        adh    = float(cpv.MedicationTakenPercent.mean()) if len(cpv) else 0.0
        dq_sc  = float(sdq.DataCompletenessPct.mean()*0.6+sdq.TimelinessScore.mean()*0.4) if len(sdq) else 85.0
        rows.append({
            "PatientPK":pid,"SiteID":sid,"SiteName":p.SiteName,"City":p.get("City",SITE_CITY.get(sid,"")),
            "AgeBucket":p.get("AgeBucket","31-45"),"Sex":p.get("Sex","M"),
            "MissedVisits":missed,"CompletedVisits":comp,"TotalVisits":total,
            "MissedVisitRate":round(missed/max(total,1),4),
            "AvgMedAdherence":round(adh,2),
            "DiaryMissingCount":int((pv.get("eDiarySubmitted","Y")=="N").sum()),
            "AE_Count":int(pv.get("AE_Reported",pd.Series([0])).sum()),
            "SiteDataQualityScore":round(dq_sc,2),
            "AgeBucket_Num":age_map.get(p.get("AgeBucket","31-45"),2),
            "Sex_Num":1 if p.get("Sex","M")=="F" else 0,
            "DroppedOut":1 if missed>=3 else 0,
        })
    return pd.DataFrame(rows)

def train_rf(feat, n_trees=200, threshold=3):
    df = feat.copy()
    df["DroppedOut"] = (df["MissedVisits"]>=threshold).astype(int)
    X = df[FEATURES]; y = df["DroppedOut"]
    if y.nunique()<2 or len(X)<10: return None,0.0,pd.DataFrame(),df
    Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=0.25,random_state=42,stratify=y)
    pipe = Pipeline([("imp",SimpleImputer(strategy="median")),
                     ("clf",RandomForestClassifier(n_estimators=n_trees,class_weight="balanced",
                                                    random_state=42,n_jobs=-1))])
    pipe.fit(Xtr,ytr)
    auc = round(float(roc_auc_score(yte,pipe.predict_proba(Xte)[:,1])),4)
    fi  = pd.DataFrame({"Feature":FEATURES,
                         "Importance":pipe.named_steps["clf"].feature_importances_}
                       ).sort_values("Importance",ascending=False)
    return pipe,auc,fi,df

# ── Session state ──────────────────────────────────────────────────
for key,val in [("notes",{}),("flagged",set()),("n_trees",200),
                ("dropout_threshold",3),("risk_cutoff",0.6),("uploaded",None)]:
    if key not in st.session_state: st.session_state[key]=val

# ── Load data ──────────────────────────────────────────────────────
if st.session_state.uploaded:
    pat_raw,vis_raw,scr_raw,dq_raw = st.session_state.uploaded; data_src="uploaded"
else:
    p,v,s,d,ok = load_csvs()
    if ok: pat_raw,vis_raw,scr_raw,dq_raw,data_src = p,v,s,d,"csv"
    else:  pat_raw,vis_raw,scr_raw,dq_raw,data_src = *gen_data(),"generated"

feat_df = build_features(pat_raw,vis_raw,dq_raw)

# ── Sidebar ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧬 ClinicalOps India")
    st.caption("Multi-Site Trial Command Center")
    st.divider()
    page = st.radio("", [
        "📊  Enrollment Overview",
        "🔻  Recruitment Funnel",
        "🏆  Site Leaderboard",
        "⚠️  Patient Risk",
        "🔍  Patient Explorer",
        "🤖  ML Model Studio",
        "📁  Data Manager",
    ], label_visibility="collapsed")
    st.divider()
    st.markdown("**Filters**")
    all_sites = sorted(pat_raw.SiteName.unique().tolist())
    sel_sites = st.multiselect("Sites", all_sites, default=all_sites)
    sel_sex   = st.multiselect("Sex", ["M","F"], default=["M","F"])
    st.divider()
    icons = {"csv":"📂 CSV files","generated":"🔧 Generated","uploaded":"📤 Uploaded"}
    st.caption(f"Patients: **{len(pat_raw)}** | Visits: **{len(vis_raw)}**")
    st.caption(f"Source: {icons.get(data_src,data_src)}")

# ── Filter ─────────────────────────────────────────────────────────
fpat  = pat_raw[pat_raw.SiteName.isin(sel_sites) & pat_raw.Sex.isin(sel_sex)]
fvis  = vis_raw[vis_raw.SiteID.isin(fpat.SiteID.unique())]
fscr  = scr_raw[scr_raw.SiteName.isin(sel_sites)]
fdq   = dq_raw[dq_raw.SiteID.isin(fpat.SiteID.unique())]
ffeat = feat_df[feat_df.SiteID.isin(fpat.SiteID.unique())].copy()

# ══════════════════════════════════════════════════════════════════
# PAGE 1 — ENROLLMENT OVERVIEW
# ══════════════════════════════════════════════════════════════════
if "Enrollment" in page:
    st.title("📊 Enrollment Overview")
    st.caption("Live recruitment metrics across all active Indian trial sites")

    n_enrolled = len(fpat)
    n_rand     = int(fpat["RandomizationDate"].notna().sum()) if "RandomizationDate" in fpat.columns else 0
    n_screened = len(fscr)
    n_target   = sum(s[5] for s in SITES if s[1] in sel_sites)
    pct_done   = round(n_enrolled/max(n_target,1)*100,1)

    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("Enrolled",    n_enrolled,  f"{pct_done}% of target")
    c2.metric("Randomized",  n_rand,      f"{round(n_rand/max(n_enrolled,1)*100)}%")
    c3.metric("Screened",    n_screened)
    c4.metric("Remaining",   max(0,n_target-n_enrolled), delta_color="inverse")
    c5.metric("Sites Active", len(sel_sites))

    st.divider()
    col_l,col_r = st.columns([2,1])
    with col_l:
        sec("Cumulative enrollment vs target")
        ets = fpat.sort_values("EnrollmentDate").copy()
        ets["Cumulative"] = range(1,len(ets)+1)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ets.EnrollmentDate,y=ets.Cumulative,mode="lines",
            name="Enrolled",line=dict(color=C["blue"],width=2.5),
            fill="tozeroy",fillcolor="rgba(59,130,246,0.07)"))
        fig.add_trace(go.Scatter(
            x=[ets.EnrollmentDate.min(),ets.EnrollmentDate.max()],y=[0,n_target],
            mode="lines",name="Target",line=dict(color=C["red"],width=1.5,dash="dot")))
        fig.update_layout(showlegend=True,
            legend=dict(orientation="h",y=1.12,x=0,font=dict(size=11)),yaxis_title="Patients")
        clean_fig(fig,300); st.plotly_chart(fig,use_container_width=True)

    with col_r:
        sec("Enrollment by city")
        city_cnt = fpat.groupby("City").size().reset_index(name="Count") if "City" in fpat.columns \
                   else fpat.groupby("SiteName").size().reset_index(name="Count").rename(columns={"SiteName":"City"})
        fig2 = px.pie(city_cnt,names="City",values="Count",hole=0.62,
                      color_discrete_sequence=[C["blue"],C["teal"],C["amber"],C["green"],C["purple"]])
        fig2.update_traces(textinfo="label+percent",textposition="outside")
        clean_fig(fig2,260); st.plotly_chart(fig2,use_container_width=True)

    col_a,col_b = st.columns(2)
    with col_a:
        sec("Weekly enrollment velocity")
        ets2 = fpat.copy()
        ets2["Week"] = pd.to_datetime(ets2.EnrollmentDate).dt.to_period("W").dt.start_time
        weekly = ets2.groupby("Week").size().reset_index(name="Count")
        fig3 = px.bar(weekly,x="Week",y="Count",color_discrete_sequence=[C["teal"]])
        fig3.update_traces(marker_cornerradius=4)
        clean_fig(fig3,240); st.plotly_chart(fig3,use_container_width=True)

    with col_b:
        sec("Age distribution")
        age_cnt = fpat.AgeBucket.value_counts().reindex(["18-30","31-45","46-60","60+"]).reset_index()
        age_cnt.columns = ["AgeBucket","Count"]
        fig4 = px.bar(age_cnt,x="AgeBucket",y="Count",color_discrete_sequence=[C["purple"]])
        fig4.update_traces(marker_cornerradius=4)
        clean_fig(fig4,240); st.plotly_chart(fig4,use_container_width=True)

# ══════════════════════════════════════════════════════════════════
# PAGE 2 — FUNNEL
# ══════════════════════════════════════════════════════════════════
elif "Funnel" in page:
    st.title("🔻 Recruitment Funnel")
    st.caption("Conversion rates across all Indian sites")

    screened   = len(fscr)
    passed     = int((fscr.ScreenResult=="Passed").sum())
    enrolled   = len(fpat)
    randomized = int(fpat["RandomizationDate"].notna().sum()) if "RandomizationDate" in fpat.columns else 0

    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Screened",  screened)
    c2.metric("Passed",    passed,    f"{round(passed/max(screened,1)*100,1)}%")
    c3.metric("Enrolled",  enrolled,  f"{round(enrolled/max(screened,1)*100,1)}%")
    c4.metric("Randomized",randomized,f"{round(randomized/max(enrolled,1)*100,1)}%")

    st.divider()
    col_l,col_r = st.columns([3,2])
    with col_l:
        sec("Overall funnel")
        fig = go.Figure(go.Funnel(
            y=["Screened","Passed Screen","Enrolled","Randomized"],
            x=[screened,passed,enrolled,randomized],
            textinfo="value+percent initial",
            marker=dict(color=[C["blue"],C["teal"],C["amber"],C["green"]]),
            connector=dict(line=dict(color="#e5e7eb",width=1))))
        clean_fig(fig,360); st.plotly_chart(fig,use_container_width=True)

    with col_r:
        sec("Screen failure reasons")
        fail = fscr[fscr.ScreenResult=="Failed"].ReasonForFailure.value_counts().reset_index()
        fail.columns = ["Reason","Count"]
        fig2 = px.bar(fail,y="Reason",x="Count",orientation="h",color_discrete_sequence=[C["red"]])
        fig2.update_traces(marker_cornerradius=4)
        fig2.update_layout(yaxis=dict(categoryorder="total ascending"))
        clean_fig(fig2,320); st.plotly_chart(fig2,use_container_width=True)

    sec("Per-site funnel comparison")
    sf = []
    for site in sel_sites:
        sp = fpat[fpat.SiteName==site]
        sf.append({"Site":site,"Screened":len(fscr[fscr.SiteName==site]),"Enrolled":len(sp),
                   "Randomized":int(sp["RandomizationDate"].notna().sum()) if "RandomizationDate" in sp.columns else 0})
    sf_melt = pd.DataFrame(sf).melt(id_vars="Site",var_name="Stage",value_name="Count")
    fig3 = px.bar(sf_melt,x="Site",y="Count",color="Stage",barmode="group",
                  color_discrete_map={"Screened":C["blue"],"Enrolled":C["amber"],"Randomized":C["green"]})
    fig3.update_traces(marker_cornerradius=4)
    clean_fig(fig3,280); st.plotly_chart(fig3,use_container_width=True)

    st.divider()
    sec("Screening data")
    res_f = st.selectbox("Filter",["All","Passed","Failed"])
    show  = fscr.copy() if res_f=="All" else fscr[fscr.ScreenResult==res_f]
    st.dataframe(show[["PatientPK","SiteName","City","ScreeningDate","ScreenResult","ReasonForFailure"]],
                 use_container_width=True,hide_index=True)
    st.download_button("⬇️ Download",show.to_csv(index=False).encode(),"screening.csv","text/csv")

# ══════════════════════════════════════════════════════════════════
# PAGE 3 — SITE LEADERBOARD
# ══════════════════════════════════════════════════════════════════
elif "Leaderboard" in page:
    st.title("🏆 Site Leaderboard")
    st.caption("Ranked by enrollment, data quality, and compliance — India sites")

    dq_agg = fdq.groupby(["SiteID","SiteName"]).agg(
        DQScore=("DataCompletenessPct","mean"),Timeliness=("TimelinessScore","mean"),
        OpenQueries=("QueriesOpen","mean")).reset_index()
    dq_agg["DataQualityScore"] = (dq_agg.DQScore*0.6+dq_agg.Timeliness*0.4).round(1)

    enr = fpat.groupby(["SiteID","SiteName"]).size().reset_index(name="Enrolled")
    rnd = (fpat[fpat.RandomizationDate.notna()].groupby("SiteID").size().reset_index(name="Randomized")
           if "RandomizationDate" in fpat.columns else pd.DataFrame(columns=["SiteID","Randomized"]))
    tbl = enr.merge(rnd,on="SiteID",how="left").merge(dq_agg,on=["SiteID","SiteName"])
    tbl["Randomized"]   = tbl.get("Randomized",0).fillna(0).astype(int)
    tbl["Target"]       = tbl.SiteID.map(SITE_TARGET)
    tbl["City"]         = tbl.SiteID.map(SITE_CITY)
    tbl["Pct Complete"] = (tbl.Enrolled/tbl.Target*100).round(1)
    tbl["Open Queries"] = tbl.OpenQueries.round(1)
    tbl = tbl.sort_values("Enrolled",ascending=False).reset_index(drop=True)
    tbl.insert(0,"Rank",range(1,len(tbl)+1))

    if len(tbl):
        c1,c2,c3 = st.columns(3)
        c1.metric("Top Site",     tbl.iloc[0].SiteName, f"{tbl.iloc[0].Enrolled} enrolled")
        bdq = tbl.sort_values("DataQualityScore",ascending=False).iloc[0]
        c2.metric("Best Quality", bdq.SiteName, f"{bdq.DataQualityScore:.1f}")
        bq  = tbl.sort_values("Open Queries",ascending=False).iloc[0]
        c3.metric("Most Queries", bq.SiteName, f"{bq['Open Queries']:.1f} avg", delta_color="inverse")

    st.divider()
    sec("Leaderboard")
    disp = tbl[["Rank","SiteName","City","Enrolled","Target","Pct Complete","Randomized","DataQualityScore","Open Queries"]
               ].rename(columns={"SiteName":"Site","DataQualityScore":"DQ Score","Pct Complete":"% Complete"})
    st.dataframe(disp,use_container_width=True,hide_index=True,
                 column_config={
                     "% Complete":st.column_config.ProgressColumn(min_value=0,max_value=100,format="%.1f%%"),
                     "DQ Score":  st.column_config.ProgressColumn(min_value=60,max_value=100,format="%.1f"),
                 })

    col_l,col_r = st.columns(2)
    with col_l:
        sec("Enrollment vs target by site")
        fig = go.Figure()
        fig.add_trace(go.Bar(name="Enrolled",x=tbl.SiteName,y=tbl.Enrolled,
                             marker_color=C["blue"],marker_cornerradius=4))
        fig.add_trace(go.Bar(name="Target",x=tbl.SiteName,y=tbl.Target,
                             marker_color="#e5e7eb",marker_cornerradius=4))
        fig.update_layout(barmode="overlay",showlegend=True,
                          legend=dict(orientation="h",y=1.1,font=dict(size=11)))
        clean_fig(fig,280); st.plotly_chart(fig,use_container_width=True)

    with col_r:
        sec("Data quality score")
        fig2 = px.bar(tbl.sort_values("DataQualityScore"),y="SiteName",x="DataQualityScore",
                      orientation="h",color="DataQualityScore",
                      color_continuous_scale=["#ef4444","#f59e0b","#10b981"],range_color=[70,100])
        fig2.update_traces(marker_cornerradius=4); fig2.update_coloraxes(showscale=False)
        fig2.update_layout(yaxis_title="",xaxis=dict(range=[60,100]))
        clean_fig(fig2,280); st.plotly_chart(fig2,use_container_width=True)

    st.download_button("⬇️ Download leaderboard",disp.to_csv(index=False).encode(),"site_leaderboard.csv","text/csv")

# ══════════════════════════════════════════════════════════════════
# PAGE 4 — PATIENT RISK
# ══════════════════════════════════════════════════════════════════
elif "Risk" in page:
    st.title("⚠️ Patient Risk & Adherence")
    st.caption("ML-powered dropout risk scores — Indian trial sites")

    pipe,auc,fi,ffeat2 = train_rf(ffeat,st.session_state.n_trees,st.session_state.dropout_threshold)
    if pipe is not None:
        sc = pipe.predict_proba(ffeat2[FEATURES])[:,1]
        ffeat2["DropoutRiskScore"] = sc.round(4)
        ffeat2["RiskTier"] = pd.cut(sc,bins=[0,0.3,st.session_state.risk_cutoff,1.001],
                                     labels=["Low","Medium","High"],right=False)
    else:
        ffeat2["DropoutRiskScore"]=0.0; ffeat2["RiskTier"]="Low"

    high=int((ffeat2.RiskTier=="High").sum()); med=int((ffeat2.RiskTier=="Medium").sum()); low=int((ffeat2.RiskTier=="Low").sum())
    avg_adh  = float(fvis[fvis.VisitStatus=="Completed"].MedicationTakenPercent.mean())
    miss_rate= (fvis.VisitStatus=="Missed").sum()/max(len(fvis),1)*100

    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("High Risk",high,delta_color="inverse"); c2.metric("Medium Risk",med)
    c3.metric("Low Risk",low); c4.metric("Avg Adherence",f"{avg_adh:.1f}%")
    c5.metric("Missed Rate",f"{miss_rate:.1f}%",delta_color="inverse")

    st.divider()
    col_l,col_r = st.columns([1,2])
    with col_l:
        sec("Risk tier breakdown")
        pie = pd.DataFrame({"Tier":["High","Medium","Low"],"Count":[high,med,low]})
        fig = px.pie(pie,names="Tier",values="Count",hole=0.62,color="Tier",
                     color_discrete_map={"High":C["red"],"Medium":C["amber"],"Low":C["green"]})
        fig.update_traces(textinfo="label+value",textposition="outside")
        clean_fig(fig,280); st.plotly_chart(fig,use_container_width=True)

    with col_r:
        sec("Medication adherence by site")
        adh_s = fvis[fvis.VisitStatus=="Completed"].groupby("SiteName").MedicationTakenPercent.mean().reset_index()
        adh_s.columns = ["Site","AvgAdh"]; adh_s = adh_s.sort_values("AvgAdh",ascending=False)
        fig2 = px.bar(adh_s,x="Site",y="AvgAdh",color="AvgAdh",
                      color_continuous_scale=["#ef4444","#f59e0b","#10b981"],range_color=[60,100])
        fig2.update_traces(marker_cornerradius=4); fig2.update_coloraxes(showscale=False)
        fig2.add_hline(y=80,line_dash="dot",line_color="#6b7280",annotation_text="80% target")
        fig2.update_layout(yaxis=dict(range=[50,105],title="Avg adherence %"))
        clean_fig(fig2,280); st.plotly_chart(fig2,use_container_width=True)

    st.divider()
    sec("High-risk patients — flag & add notes")
    hr = ffeat2[ffeat2.RiskTier=="High"].sort_values("DropoutRiskScore",ascending=False)
    for _,row in hr.iterrows():
        pid = row.PatientPK
        icon = "🚨" if pid in st.session_state.flagged else "⚠️"
        with st.expander(f"{icon} {pid}  |  Score: {row.DropoutRiskScore:.3f}  |  {row.SiteName}  |  Missed: {int(row.MissedVisits)}  |  Adh: {row.AvgMedAdherence:.1f}%"):
            c1,c2 = st.columns([3,1])
            with c1:
                note = st.text_area("Clinical note",value=st.session_state.notes.get(pid,""),
                                    placeholder="Add notes...",key=f"note_{pid}",height=80)
                st.session_state.notes[pid]=note
            with c2:
                st.write("")
                if pid in st.session_state.flagged:
                    if st.button("✅ Remove flag",key=f"uf_{pid}"): st.session_state.flagged.discard(pid); st.rerun()
                else:
                    if st.button("🚨 Flag",key=f"fl_{pid}",type="primary"): st.session_state.flagged.add(pid); st.rerun()

    st.divider()
    export = ffeat2[["PatientPK","SiteName","City","DropoutRiskScore","RiskTier",
                      "MissedVisits","AvgMedAdherence","DiaryMissingCount"]].copy()
    export["ManuallyFlagged"] = export.PatientPK.isin(st.session_state.flagged)
    export["ClinicalNote"]    = export.PatientPK.map(st.session_state.notes).fillna("")
    st.download_button("⬇️ Download full risk report",export.to_csv(index=False).encode(),"risk_report.csv","text/csv")

# ══════════════════════════════════════════════════════════════════
# PAGE 5 — PATIENT EXPLORER
# ══════════════════════════════════════════════════════════════════
elif "Explorer" in page:
    st.title("🔍 Patient Explorer")
    st.caption("Search and deep-dive into any patient record")

    pipe,auc,fi,ffeat2 = train_rf(ffeat,st.session_state.n_trees,st.session_state.dropout_threshold)
    if pipe is not None:
        ffeat2["DropoutRiskScore"] = pipe.predict_proba(ffeat2[FEATURES])[:,1].round(4)
        ffeat2["RiskTier"] = pd.cut(ffeat2["DropoutRiskScore"],
                                     bins=[0,0.3,st.session_state.risk_cutoff,1.001],
                                     labels=["Low","Medium","High"],right=False)
    else: ffeat2["DropoutRiskScore"]=0.0; ffeat2["RiskTier"]="Low"

    col1,col2,col3 = st.columns(3)
    with col1: search = st.text_input("Search patient ID",placeholder="e.g. PAT0042")
    with col2: risk_f = st.selectbox("Risk tier",["All","High","Medium","Low"])
    with col3: site_f = st.selectbox("Site",["All"]+sorted(ffeat2.SiteName.unique().tolist()))

    view = ffeat2.copy()
    if search:      view = view[view.PatientPK.str.upper().str.contains(search.upper())]
    if risk_f!="All": view = view[view.RiskTier==risk_f]
    if site_f!="All": view = view[view.SiteName==site_f]

    st.caption(f"Showing {len(view)} of {len(ffeat2)} patients")
    disp = view[["PatientPK","SiteName","City","RiskTier","DropoutRiskScore",
                  "MissedVisits","AvgMedAdherence","DiaryMissingCount","AE_Count"]].copy()
    disp.columns = ["Patient ID","Site","City","Risk Tier","Risk Score",
                    "Missed Visits","Avg Adherence %","Diary Missing","AEs"]
    st.dataframe(disp,use_container_width=True,hide_index=True,
                 column_config={"Risk Score":st.column_config.ProgressColumn(min_value=0,max_value=1,format="%.3f")})

    st.divider()
    sec("Individual patient deep-dive")
    pids = sorted(view.PatientPK.tolist())
    if pids:
        sel_pid   = st.selectbox("Select patient",pids)
        pat_row   = view[view.PatientPK==sel_pid].iloc[0]
        pat_visits= fvis[fvis.PatientPK==sel_pid].sort_values("ScheduledDate")

        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Risk Score",f"{pat_row.DropoutRiskScore:.3f}")
        c2.metric("Risk Tier",str(pat_row.RiskTier))
        c3.metric("Missed Visits",int(pat_row.MissedVisits))
        c4.metric("Avg Adherence",f"{pat_row.AvgMedAdherence:.1f}%")

        if len(pat_visits):
            sec("Visit timeline")
            vcols = [c for c in ["VisitName","ScheduledDate","VisitStatus","MedicationTakenPercent",
                                  "eDiarySubmitted","AE_Reported"] if c in pat_visits.columns]
            st.dataframe(pat_visits[vcols].rename(columns={
                "VisitName":"Visit","ScheduledDate":"Date","VisitStatus":"Status",
                "MedicationTakenPercent":"Med %","eDiarySubmitted":"Diary","AE_Reported":"AE"
            }),use_container_width=True,hide_index=True)
            comp = pat_visits[pat_visits.VisitStatus=="Completed"]
            if len(comp):
                sec("Adherence chart")
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=comp.ScheduledDate,y=comp.MedicationTakenPercent,
                    mode="lines+markers",line=dict(color=C["blue"],width=2),marker=dict(size=7)))
                fig.add_hline(y=80,line_dash="dot",line_color=C["red"],annotation_text="80% target")
                fig.update_layout(yaxis=dict(range=[0,105],title="Medication %"))
                clean_fig(fig,220); st.plotly_chart(fig,use_container_width=True)

        sec("Add note / flag patient")
        col_a,col_b = st.columns([3,1])
        with col_a:
            note_val = st.text_area("Clinical note",value=st.session_state.notes.get(sel_pid,""),
                                     key=f"exp_note_{sel_pid}",height=90)
        with col_b:
            st.write("")
            if st.button("💾 Save note"): st.session_state.notes[sel_pid]=note_val; st.rerun()
            if sel_pid in st.session_state.flagged:
                if st.button("✅ Remove flag"): st.session_state.flagged.discard(sel_pid); st.rerun()
            else:
                if st.button("🚨 Flag patient",type="primary"): st.session_state.flagged.add(sel_pid); st.rerun()
    else:
        st.info("No patients match the current filters.")

# ══════════════════════════════════════════════════════════════════
# PAGE 6 — ML MODEL STUDIO
# ══════════════════════════════════════════════════════════════════
elif "ML" in page:
    st.title("🤖 ML Model Studio")
    st.caption("Tune the dropout risk model and run what-if scenarios")

    col_set,col_run = st.columns([3,1])
    with col_set:
        sec("Model settings")
        n_trees = st.slider("Number of trees",50,500,st.session_state.n_trees,50)
        thresh  = st.slider("Dropout threshold (missed visits)",1,6,st.session_state.dropout_threshold)
        rcut    = st.slider("High-risk cutoff",0.3,0.9,st.session_state.risk_cutoff,0.05)
    with col_run:
        st.write(""); st.write("")
        if st.button("🚀 Train model",use_container_width=True,type="primary"):
            st.session_state.n_trees=n_trees; st.session_state.dropout_threshold=thresh
            st.session_state.risk_cutoff=rcut; st.rerun()

    st.divider()
    with st.spinner("Training Random Forest..."):
        pipe,auc,fi,ffeat2 = train_rf(ffeat,st.session_state.n_trees,st.session_state.dropout_threshold)

    if pipe is None:
        st.warning("Not enough positive samples — lower the dropout threshold."); st.stop()

    scores = pipe.predict_proba(ffeat2[FEATURES])[:,1]
    ffeat2["DropoutRiskScore"] = scores.round(4)
    ffeat2["RiskTier"] = pd.cut(scores,bins=[0,0.3,st.session_state.risk_cutoff,1.001],
                                 labels=["Low","Medium","High"],right=False)

    c1,c2,c3,c4 = st.columns(4)
    c1.metric("ROC AUC",f"{auc:.4f}"); c2.metric("Trees",st.session_state.n_trees)
    c3.metric("Dropout threshold",f"≥{st.session_state.dropout_threshold} missed")
    c4.metric("High-risk count",int((ffeat2.RiskTier=="High").sum()))

    col_l,col_r = st.columns(2)
    with col_l:
        sec("Feature importance")
        fig = px.bar(fi.sort_values("Importance"),y="Feature",x="Importance",orientation="h",
                     color="Importance",color_continuous_scale=["#bfdbfe","#1d4ed8"])
        fig.update_traces(marker_cornerradius=4); fig.update_coloraxes(showscale=False)
        clean_fig(fig,340); st.plotly_chart(fig,use_container_width=True)

    with col_r:
        sec("Risk score distribution")
        fig2 = px.histogram(ffeat2,x="DropoutRiskScore",nbins=30,color_discrete_sequence=[C["purple"]])
        fig2.update_traces(marker_cornerradius=3)
        fig2.add_vline(x=0.3,line_dash="dot",line_color=C["amber"],annotation_text="Medium threshold")
        fig2.add_vline(x=st.session_state.risk_cutoff,line_dash="dot",line_color=C["red"],annotation_text="High threshold")
        clean_fig(fig2,340); st.plotly_chart(fig2,use_container_width=True)

    st.divider()
    sec("What-if predictor — simulate a hypothetical patient")
    col1,col2,col3 = st.columns(3)
    with col1:
        wi_missed=st.number_input("Missed visits",0,8,2)
        wi_comp  =st.number_input("Completed visits",0,8,5)
        wi_adh   =st.slider("Avg adherence %",0.0,100.0,75.0,1.0)
    with col2:
        wi_diary =st.number_input("Diary missing",0,8,1)
        wi_ae    =st.number_input("Adverse events",0,5,0)
        wi_dq    =st.slider("Site data quality",60.0,100.0,85.0,1.0)
    with col3:
        wi_age=st.selectbox("Age bucket",["18-30","31-45","46-60","60+"],index=1)
        wi_sex=st.selectbox("Sex",["M","F"])

    age_map={"18-30":1,"31-45":2,"46-60":3,"60+":4}
    total_v=wi_missed+wi_comp
    wi_input=pd.DataFrame([{
        "MissedVisits":wi_missed,"CompletedVisits":wi_comp,"AvgMedAdherence":wi_adh,
        "DiaryMissingCount":wi_diary,"AE_Count":wi_ae,"SiteDataQualityScore":wi_dq,
        "AgeBucket_Num":age_map[wi_age],"Sex_Num":1 if wi_sex=="F" else 0,
        "MissedVisitRate":round(wi_missed/max(total_v,1),4)}])
    wi_score=float(pipe.predict_proba(wi_input)[0,1])
    wi_tier =("High" if wi_score>=st.session_state.risk_cutoff else "Medium" if wi_score>=0.3 else "Low")
    tc={"High":C["red"],"Medium":C["amber"],"Low":C["green"]}[wi_tier]

    st.markdown(f"""
    <div style="margin-top:16px;padding:20px 24px;border-radius:12px;
         border:2px solid {tc};background:{tc}12;display:flex;align-items:center;gap:24px">
        <div style="font-size:44px;font-weight:700;color:{tc};line-height:1">{wi_score:.3f}</div>
        <div><div style="font-size:20px;font-weight:600;color:{tc}">{wi_tier} Risk</div>
             <div style="font-size:13px;color:#6b7280;margin-top:2px">Based on current patient profile</div></div>
    </div>""",unsafe_allow_html=True)

    st.divider()
    st.download_button("⬇️ Download scored patients",
        ffeat2[["PatientPK","SiteName","City","DropoutRiskScore","RiskTier","MissedVisits","AvgMedAdherence"]
               ].to_csv(index=False).encode(),"patient_risk_scores.csv","text/csv")

# ══════════════════════════════════════════════════════════════════
# PAGE 7 — DATA MANAGER
# ══════════════════════════════════════════════════════════════════
elif "Data" in page:
    st.title("📁 Data Manager")
    st.caption("Upload your own EDC exports, preview datasets, check data quality")

    tab1,tab2,tab3 = st.tabs(["📤 Upload your data","🔍 Preview datasets","📊 Data quality"])

    with tab1:
        st.info("Upload your own CSV exports from EDC/EMR systems. Columns must match the schema below.")
        col_l,col_r = st.columns([1,1])
        with col_l:
            st.markdown("**Required columns per file**")
            st.markdown("""
- `dim_patient.csv` — PatientPK, Sex, AgeBucket, EnrollmentDate, SiteID
- `fact_visits.csv` — PatientPK, SiteID, VisitName, ScheduledDate, VisitStatus, MedicationTakenPercent, eDiarySubmitted, AE_Reported
- `fact_screening_enrollment.csv` — PatientPK, SiteID, ScreeningDate, ScreenResult, ReasonForFailure
- `fact_data_quality.csv` — SiteID, Date, DataCompletenessPct, TimelinessScore, QueriesOpen
            """)
        with col_r:
            up_pat=st.file_uploader("dim_patient.csv",type="csv")
            up_vis=st.file_uploader("fact_visits.csv",type="csv")
            up_scr=st.file_uploader("fact_screening_enrollment.csv",type="csv")
            up_dq =st.file_uploader("fact_data_quality.csv",type="csv")

        if all([up_pat,up_vis,up_scr,up_dq]):
            if st.button("✅ Load uploaded data",type="primary"):
                try:
                    u_pat=pd.read_csv(up_pat); u_pat["EnrollmentDate"]=pd.to_datetime(u_pat["EnrollmentDate"])
                    u_vis=pd.read_csv(up_vis); u_vis["ScheduledDate"]=pd.to_datetime(u_vis["ScheduledDate"])
                    u_scr=pd.read_csv(up_scr); u_dq=pd.read_csv(up_dq)
                    for df in [u_pat,u_vis,u_scr,u_dq]:
                        if "SiteName" not in df.columns and "SiteID" in df.columns:
                            df["SiteName"]=df["SiteID"].map(SITE_NAME).fillna("Unknown")
                        if "City" not in df.columns and "SiteID" in df.columns:
                            df["City"]=df["SiteID"].map(SITE_CITY).fillna("Unknown")
                    st.session_state.uploaded=(u_pat,u_vis,u_scr,u_dq)
                    st.success(f"Loaded {len(u_pat)} patients, {len(u_vis)} visits."); st.rerun()
                except Exception as e: st.error(f"Error: {e}")
        if st.session_state.uploaded:
            if st.button("🗑️ Clear uploaded data"): st.session_state.uploaded=None; st.rerun()

    with tab2:
        ds=st.selectbox("Choose dataset",["Patients","Visits","Screening","Data Quality"])
        n_rows=st.slider("Rows to show",10,200,50)
        dm={"Patients":fpat,"Visits":fvis,"Screening":fscr,"Data Quality":fdq}
        chosen=dm[ds].head(n_rows)
        st.caption(f"Showing {len(chosen)} of {len(dm[ds])} rows")
        st.dataframe(chosen,use_container_width=True,hide_index=True)
        st.download_button(f"⬇️ Download {ds.lower()}",dm[ds].to_csv(index=False).encode(),
                           f"{ds.lower().replace(' ','_')}.csv","text/csv")

    with tab3:
        for name,df in {"Patients":fpat,"Visits":fvis,"Screening":fscr,"Data Quality":fdq}.items():
            with st.expander(f"{name} — {len(df)} rows"):
                pct=((1-df.isnull().sum()/len(df))*100).round(1)
                dqd=pd.DataFrame({"Column":pct.index,"Completeness %":pct.values})
                inc=dqd[dqd["Completeness %"]<100]
                if len(inc):
                    st.dataframe(inc.sort_values("Completeness %"),use_container_width=True,hide_index=True,
                                 column_config={"Completeness %":st.column_config.ProgressColumn(
                                     min_value=0,max_value=100,format="%.1f%%")})
                else: st.success("All columns are 100% complete.")
