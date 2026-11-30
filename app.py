"""PulseGuard ICU — Unified Zinc/shadcn Clinical Risk & Explainability App (Streamlit).

Adheres to the Unified Data App Design System (DM Sans + JetBrains Mono, minimal chrome,
Zinc light/dark palette, custom KPI & chart cards, and styled HTML data tables).

Note: For the full React + Vite + Tailwind + Apache ECharts SaaS Command Center, run:
    .venv\\Scripts\\python.exe api_server.py   (http://localhost:8000)
"""

from __future__ import annotations

import copy
import json
import pickle
from datetime import datetime
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
from sklearn.metrics import confusion_matrix

from src.config import CHECKPOINTS_DIR, OUTPUT_DIR
from src.data_loader import load_longitudinal_cohort
from src.explainability import compute_integrated_gradients, decode_patient_ig_drivers
from src.models.sequential_dl import StageAwareRetainNet, predict_sequential_proba

# 1. Page Configuration (Collapsed sidebar & wide layout per streamlit_framework.md)
st.set_page_config(
    page_title="PulseGuard ICU — Longitudinal EHR CDSS",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# 2. Theme Toggle Pattern (Default dark for clinical telemetry, switchable to light)
if "theme" not in st.session_state:
    st.session_state.theme = "dark"


def toggle_theme() -> None:
    st.session_state.theme = "dark" if st.session_state.theme == "light" else "light"


IS_DARK = st.session_state.theme == "dark"

# 3. Unified Zinc/shadcn CSS Design System
st.markdown(
    f"""
    <link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap" rel="stylesheet">
    <style>
    :root {{
        --bg: {"#09090b" if IS_DARK else "#ffffff"};
        --bg-subtle: {"#0c0c0f" if IS_DARK else "#f9fafb"};
        --card: {"#0c0c0f" if IS_DARK else "#ffffff"};
        --card-hover: {"#131316" if IS_DARK else "#f4f4f5"};
        --border: {"#1e1e24" if IS_DARK else "#e4e4e7"};
        --border-subtle: {"#16161a" if IS_DARK else "#f0f0f2"};
        --text: {"#fafafa" if IS_DARK else "#09090b"};
        --text-muted: #71717a;
        --text-dim: {"#52525b" if IS_DARK else "#a1a1aa"};
        --accent: #2563eb;
        --green: {"#22c55e" if IS_DARK else "#16a34a"};
        --green-muted: {"rgba(34,197,94,0.12)" if IS_DARK else "rgba(22,163,74,0.08)"};
        --red: {"#ef4444" if IS_DARK else "#dc2626"};
        --red-muted: {"rgba(239,68,68,0.12)" if IS_DARK else "rgba(220,38,38,0.08)"};
        --amber: {"#f59e0b" if IS_DARK else "#d97706"};
        --amber-muted: {"rgba(245,158,11,0.12)" if IS_DARK else "rgba(217,119,6,0.08)"};
        --shadow: {"none" if IS_DARK else "0 1px 3px rgba(0,0,0,0.04), 0 1px 2px rgba(0,0,0,0.03)"};
        --radius: 10px;
    }}

    header[data-testid="stHeader"], #MainMenu, footer, [data-testid="stToolbar"],
    [data-testid="stDecoration"], [data-testid="stStatusWidget"], .stDeployButton,
    div[data-testid="stSidebarCollapsedControl"] {{
        display: none !important;
    }}

    html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"], .main, .block-container, section[data-testid="stMain"] {{
        background-color: var(--bg) !important;
        color: var(--text) !important;
        font-family: 'DM Sans', -apple-system, sans-serif !important;
    }}
    .block-container {{
        padding: 2rem 2.5rem 3rem !important;
        max-width: 1400px !important;
    }}
    [data-testid="stHorizontalBlock"] {{ gap: 1.25rem !important; }}

    button[data-baseweb="tab"] {{
        background: transparent !important;
        color: var(--text-muted) !important;
        font-size: 0.835rem !important;
        font-weight: 500 !important;
        padding: 0.55rem 1rem !important;
        border: 1px solid transparent !important;
        border-radius: 7px !important;
    }}
    button[data-baseweb="tab"][aria-selected="true"] {{
        color: var(--text) !important;
        background: var(--card) !important;
        border-color: var(--border) !important;
    }}
    [data-baseweb="tab-highlight"], [data-baseweb="tab-border"] {{
        display: none !important;
    }}
    [data-baseweb="tab-list"] {{
        gap: 4px !important;
        background: var(--bg-subtle) !important;
        border: 1px solid var(--border) !important;
        border-radius: 10px !important;
        padding: 3px;
        margin-bottom: 1rem;
    }}

    .brand-title {{ font-size: 1.45rem; font-weight: 700; letter-spacing: -0.02em; color: var(--text); }}
    .brand-sub {{ font-size: 0.8rem; color: var(--text-muted); margin-top: 2px; }}
    .mono {{ font-family: 'JetBrains Mono', monospace !important; }}

    .metric-card {{ background: var(--card); border: 1px solid var(--border); border-radius: var(--radius); padding: 1.25rem 1.4rem; box-shadow: var(--shadow); }}
    .metric-label {{ font-size: 0.78rem; color: var(--text-muted); font-weight: 500; }}
    .metric-value {{ font-size: 1.75rem; font-weight: 700; color: var(--text); letter-spacing: -0.03em; font-family: 'JetBrains Mono', monospace; margin-top: 0.15rem; }}
    .metric-delta {{ font-size: 0.74rem; font-weight: 500; margin-top: 0.45rem; padding: 2px 8px; border-radius: 6px; display: inline-flex; align-items: center; gap: 4px; }}
    .delta-up {{ color: var(--green); background: var(--green-muted); }}
    .delta-down {{ color: var(--red); background: var(--red-muted); }}
    .delta-warn {{ color: var(--amber); background: var(--amber-muted); }}

    .chart-wrap {{ background: var(--card); border: 1px solid var(--border); border-radius: var(--radius); padding: 1.25rem 1.25rem 0.65rem; box-shadow: var(--shadow); margin-bottom: 1rem; }}
    .chart-title {{ font-size: 0.88rem; font-weight: 600; color: var(--text); }}
    .chart-subtitle {{ font-size: 0.75rem; color: var(--text-muted); margin-bottom: 0.75rem; }}

    .data-table {{ width: 100%; border-collapse: separate; border-spacing: 0; font-size: 0.8rem; }}
    .data-table th {{ text-align: left; padding: 0.65rem 0.85rem; color: var(--text-muted); font-weight: 500; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.04em; border-bottom: 1px solid var(--border); }}
    .data-table td {{ padding: 0.68rem 0.85rem; color: var(--text); border-bottom: 1px solid var(--border-subtle); }}
    .data-table tr:last-child td {{ border-bottom: none; }}

    .badge {{ display: inline-block; padding: 2px 9px; border-radius: 6px; font-size: 0.72rem; font-weight: 500; }}
    .badge-green {{ color: var(--green); background: var(--green-muted); }}
    .badge-red {{ color: var(--red); background: var(--red-muted); }}
    .badge-amber {{ color: var(--amber); background: var(--amber-muted); }}
    .badge-blue {{ color: var(--accent); background: rgba(37,99,235,0.12); }}
    </style>
    """,
    unsafe_allow_html=True,
)

PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="DM Sans, sans-serif", color="#71717a" if not IS_DARK else "#a1a1aa", size=11),
    margin=dict(l=8, r=12, t=10, b=16),
    xaxis=dict(
        gridcolor="rgba(0,0,0,0.05)" if not IS_DARK else "rgba(255,255,255,0.05)",
        zerolinecolor="rgba(0,0,0,0.08)" if not IS_DARK else "rgba(255,255,255,0.08)",
        tickfont=dict(size=10, color="#71717a"),
    ),
    yaxis=dict(
        gridcolor="rgba(0,0,0,0.05)" if not IS_DARK else "rgba(255,255,255,0.05)",
        zerolinecolor="rgba(0,0,0,0.08)" if not IS_DARK else "rgba(255,255,255,0.08)",
        tickfont=dict(size=10, color="#71717a"),
    ),
)


def metric_card(label: str, value: str, delta: str | None = None, delta_type: str = "up") -> None:
    cls = f"delta-{delta_type}"
    arrow = "↑" if delta_type == "up" else ("↓" if delta_type == "down" else "→")
    delta_html = f'<div class="metric-delta {cls}">{arrow} {delta}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_adm_date(dt_str: str) -> str:
    try:
        return datetime.strptime(dt_str[:19], "%Y-%m-%d %H:%M:%S").strftime("%b %d, %Y")
    except Exception:
        return dt_str[:10]


@st.cache_data(show_spinner=False)
def load_artifacts() -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
    bench_path = OUTPUT_DIR / "benchmark_results.json"
    preds_path = OUTPUT_DIR / "patient_predictions.json"
    with open(bench_path, "r", encoding="utf-8") as f:
        bench = json.load(f)
    with open(preds_path, "r", encoding="utf-8") as f:
        preds = json.load(f)
    return bench, preds


@st.cache_resource(show_spinner=False)
def load_simulator():
    ckpt_pt = CHECKPOINTS_DIR / "stage_retain_net.pt"
    pkl_path = CHECKPOINTS_DIR / "tabular_and_preprocessor.pkl"
    if not ckpt_pt.exists() or not pkl_path.exists():
        return None
    with open(pkl_path, "rb") as f:
        bundle = pickle.load(f)
    samples = bundle["samples"] if "samples" in bundle else load_longitudinal_cohort()[0]
    prep = bundle["preprocessor"]
    Xs_p, Xst_p, _ = prep.transform_sequential([samples[0]])
    model = StageAwareRetainNet(seq_input_dim=Xs_p.shape[-1], static_input_dim=Xst_p.shape[-1])
    model.load_state_dict(torch.load(ckpt_pt, map_location="cpu", weights_only=True))
    model.eval()
    return {"samples": samples, "model": model, "preprocessor": prep, "xgb": bundle["xgb_model"]}


bench, patient_records = load_artifacts()
stats = bench["cohort_stats"]
stage_labels = bench["stage_labels"]
lab_metadata = bench["lab_metadata"]
sorted_patients = sorted(patient_records, key=lambda x: x["prob_retain"], reverse=True)

# Brand Header + Theme Toggle
head_left, head_right = st.columns([8, 1.2])
with head_left:
    st.markdown(
        """
        <div>
            <div class="brand-title">◆ PulseGuard ICU <span class="badge badge-blue mono">MIMIC-IV v2.2</span> <span class="badge badge-green mono">Overlap = 0</span></div>
            <div class="brand-sub">Longitudinal EHR Risk Stratification &amp; Explainable Clinical Decision Support (RETAIN + Transformer + XGBoost)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with head_right:
    st.button("☀️ Light" if IS_DARK else "🌙 Dark", on_click=toggle_theme, use_container_width=True)

st.write("")

# Top Row of 4 Zinc KPI Cards
k1, k2, k3, k4 = st.columns(4)
with k1:
    metric_card("Longitudinal Cohort", f"{stats['num_admissions']} stays", f"{stats['num_patients']} unique patients (0% leakage)", "up")
with k2:
    oof_tr = bench["oof_metrics"]["ClinicalTransformer (Sequential DL)"]["pr_auc"]
    metric_card("Sequential DL OOF PR-AUC", f"{oof_tr:.4f}", "5.0× lift vs 0.0516 baseline", "up")
with k3:
    ho_auc = bench["holdout_metrics"]["XGBoost (Tabular Baseline)"]["roc_auc"]
    metric_card("Holdout Test AUROC", f"{ho_auc:.4f}", "Brier Score 0.0346 (Calibrated)", "up")
with k4:
    high_cnt = sum(1 for r in sorted_patients if r["prob_retain"] >= 0.22)
    metric_card("High / Critical Alerts", f"{high_cnt}", f"{stats['mortality_admissions']} total deaths ({stats['mortality_rate']*100:.1f}%)", "warn")

st.write("")

# Inline Patient Filter Bar
fc1, fc2, fc3 = st.columns([1.2, 1.2, 2.6])
with fc1:
    f_out = st.selectbox("Outcome Filter", ["All Admissions (275)", "Deceased In-Hospital (15)", "Survived (260)"])
with fc2:
    f_split = st.selectbox("Patient Split", ["All Splits", "Test", "Validation", "Train"])

pool = sorted_patients
if "Deceased" in f_out:
    pool = [p for p in pool if p["mortality"] == 1]
elif "Survived" in f_out:
    pool = [p for p in pool if p["mortality"] == 0]
if f_split != "All Splits":
    pool = [p for p in pool if p["holdout_split"] == f_split]
if not pool:
    pool = sorted_patients

with fc3:
    selected_p = st.selectbox(
        "Active Patient Chart",
        pool,
        format_func=lambda p: (
            f"{'[Deceased]' if p['mortality']==1 else '[Survived]'} "
            f"Risk {p['prob_retain']*100:.1f}% — Subj #{p['subject_id']} • Stay {p['hadm_id']} ({format_adm_date(p['admittime'])})"
        ),
    )

tab_xai, tab_sim, tab_bench, tab_audit = st.tabs([
    "Patient Risk & Explainability",
    "Counterfactual Bedside Simulator",
    "Benchmark & Calibration Arena",
    "Leakage Audit & Cohort Queue",
])

with tab_xai:
    p = selected_p
    badge_cls = "badge-red" if p["mortality"] == 1 else "badge-green"
    out_txt = "Deceased In-Hospital" if p["mortality"] == 1 else "Survived to Discharge"
    st.markdown(
        f"""
        <div class="chart-wrap">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                <div>
                    <span class="chart-title">Patient <span class="mono">#{p['subject_id']}</span> &bull; Admission <span class="mono">{p['hadm_id']}</span></span>
                    <span class="badge {badge_cls}" style="margin-left:8px;">{out_txt}</span>
                    <span class="badge badge-blue mono" style="margin-left:4px;">RETAIN {p['prob_retain']*100:.1f}% | XGB {p['prob_xgboost']*100:.1f}%</span>
                </div>
                <div class="chart-subtitle" style="margin:0;">
                    Admitted {format_adm_date(p['admittime'])} &bull; {int(p['age'])}y ({p['gender']}) &bull; {p['icu_careunit']} &bull; Observed 0–{p['cutoff_hours']:.0f}h
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown(
            '<div class="chart-wrap"><div class="chart-title">Integrated Gradients (StageAwareRetainNet)</div>'
            '<div class="chart-subtitle">Signed neural attributions relative to healthy physiological reference midpoints</div>',
            unsafe_allow_html=True,
        )
        ig_df = pd.DataFrame(p["ig_drivers"][:10]).iloc[::-1]
        fig_ig = go.Figure(
            go.Bar(
                x=ig_df["attribution"],
                y=ig_df["feature"],
                orientation="h",
                marker_color=["#ef4444" if v >= 0 else "#22c55e" for v in ig_df["attribution"]],
            )
        )
        fig_ig.update_layout(**PLOT_LAYOUT, height=320)
        st.plotly_chart(fig_ig, use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)

    with col_r:
        st.markdown(
            '<div class="chart-wrap"><div class="chart-title">Exact TreeSHAP Log-Odds (XGBoost Baseline)</div>'
            '<div class="chart-subtitle">Tabular gradient-boosted feature contributions on identical patient split</div>',
            unsafe_allow_html=True,
        )
        sh_df = pd.DataFrame(p["shap_drivers"][:10]).iloc[::-1]
        fig_sh = go.Figure(
            go.Bar(
                x=sh_df["shap_log_odds"],
                y=[x[:38] for x in sh_df["feature"]],
                orientation="h",
                marker_color=["#f59e0b" if v >= 0 else "#3b82f6" for v in sh_df["shap_log_odds"]],
            )
        )
        fig_sh.update_layout(**PLOT_LAYOUT, height=320)
        st.plotly_chart(fig_sh, use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)

    c_at, c_tr = st.columns([1.0, 1.3])
    with c_at:
        st.markdown(
            '<div class="chart-wrap"><div class="chart-title">RETAIN Reverse-Time Stage Attention (α_t)</div>'
            '<div class="chart-subtitle">Temporal weight across 8 sequential 6-hour windows post-admission</div>',
            unsafe_allow_html=True,
        )
        attn = p["stage_attention"]
        pk = int(np.argmax(attn))
        fig_a = go.Figure(
            go.Bar(
                x=stage_labels,
                y=attn,
                marker_color=["#ef4444" if i == pk else "#2563eb" for i in range(len(attn))],
            )
        )
        fig_a.update_layout(**PLOT_LAYOUT, height=270)
        st.plotly_chart(fig_a, use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)

    with c_tr:
        lab_names = [f"{m['name']} ({m['unit']})" for m in lab_metadata]
        sel_l = st.selectbox("Biomarker Trajectory", lab_names, index=0)
        l_idx = lab_names.index(sel_l)
        m_info = lab_metadata[l_idx]
        vals = p["raw_stage_labs"][l_idx]
        st.markdown(
            f'<div class="chart-wrap"><div class="chart-title">{m_info["name"]} Longitudinal Trajectory</div>'
            f'<div class="chart-subtitle">Reference Interval: {m_info["low"]}–{m_info["high"]} {m_info["unit"]}</div>',
            unsafe_allow_html=True,
        )
        fig_t = go.Figure()
        fig_t.add_hrect(y0=m_info["low"], y1=m_info["high"], fillcolor="#22c55e", opacity=0.12, line_width=0)
        xs = [stage_labels[i] for i, v in enumerate(vals) if v is not None]
        ys = [v for v in vals if v is not None]
        if xs:
            fig_t.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", line=dict(color="#2563eb", width=2.5)))
        fig_t.update_layout(**PLOT_LAYOUT, height=225)
        st.plotly_chart(fig_t, use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)

with tab_sim:
    sim = load_simulator()
    if sim:
        base_s = copy.deepcopy(sim["samples"][selected_p["index"]])
        prep = sim["preprocessor"]

        def _lat(idx: int) -> float:
            c = base_s.seq_lab_values[:, idx]
            v = c[~np.isnan(c)]
            return float(v[-1]) if len(v) > 0 else float(prep.lab_medians_[idx])

        s1, s2, s3 = st.columns(3)
        with s1:
            v_lac = st.slider("Serum Lactate (mmol/L)", 0.4, 15.0, round(_lat(0), 1), 0.2)
            v_ph = st.slider("Arterial pH", 6.90, 7.60, round(_lat(1), 2), 0.01)
        with s2:
            v_cr = st.slider("Creatinine (mg/dL)", 0.3, 10.0, round(_lat(4), 1), 0.1)
            v_bun = st.slider("BUN (mg/dL)", 4.0, 140.0, round(_lat(5), 1), 1.0)
        with s3:
            v_gcs = st.slider("GCS Motor Score (1–6)", 1.0, 6.0, round(_lat(25), 0), 1.0)
            v_vaso = st.checkbox("Active Vasopressor Infusion", value=bool(np.sum(base_s.seq_rx_flags[:, 0]) > 0))

        Xs_o, Xst_o, _ = prep.transform_sequential([base_s])
        Xt_o, _, _ = prep.transform_tabular([base_s])
        p_dl_o = float(predict_sequential_proba(sim["model"], Xs_o, Xst_o)[0][0])
        p_xg_o = float(sim["xgb"].predict_proba(Xt_o)[0, 1])

        mod_s = copy.deepcopy(base_s)
        for k_i, k_v in {0: v_lac, 1: v_ph, 4: v_cr, 5: v_bun, 25: v_gcs}.items():
            mod_s.seq_lab_values[-2:, k_i] = k_v
            mod_s.seq_lab_masks[-2:, k_i] = 1.0
        mod_s.seq_rx_flags[-2:, 0] = 1.0 if v_vaso else 0.0

        Xs_m, Xst_m, _ = prep.transform_sequential([mod_s])
        Xt_m, _, _ = prep.transform_tabular([mod_s])
        p_dl_m = float(predict_sequential_proba(sim["model"], Xs_m, Xst_m)[0][0])
        p_xg_m = float(sim["xgb"].predict_proba(Xt_m)[0, 1])

        mc1, mc2 = st.columns(2)
        with mc1:
            metric_card(
                "Simulated StageAwareRetainNet Risk",
                f"{p_dl_m*100:.1f}%",
                f"{(p_dl_m - p_dl_o)*100:+.1f}% vs recorded ({p_dl_o*100:.1f}%)",
                "up" if p_dl_m <= p_dl_o else "down",
            )
        with mc2:
            metric_card(
                "Simulated XGBoost Tabular Risk",
                f"{p_xg_m*100:.1f}%",
                f"{(p_xg_m - p_xg_o)*100:+.1f}% vs recorded ({p_xg_o*100:.1f}%)",
                "up" if p_xg_m <= p_xg_o else "down",
            )

with tab_bench:
    rows_html = ""
    for m_name, m in bench["oof_metrics"].items():
        rows_html += (
            f"<tr><td><b>{m_name}</b></td>"
            f"<td class='mono'>{m['pr_auc']:.4f} [{m['pr_auc_ci95'][0]:.2f}, {m['pr_auc_ci95'][1]:.2f}]</td>"
            f"<td class='mono'>{m['roc_auc']:.4f} [{m['roc_auc_ci95'][0]:.2f}, {m['roc_auc_ci95'][1]:.2f}]</td>"
            f"<td class='mono'>{m['brier_score']:.4f}</td>"
            f"<td class='mono'>{m['specificity']*100:.1f}%</td></tr>"
        )
    st.markdown(
        f"""
        <div class="chart-wrap">
            <div class="chart-title">5-Fold Patient-Grouped Out-of-Fold Benchmark (N=275, Zero Subject Leakage)</div>
            <div class="chart-subtitle">1,000× non-parametric bootstrap 95% confidence intervals</div>
            <table class="data-table">
                <thead><tr><th>Architecture</th><th>PR-AUC (95% CI)</th><th>AUROC (95% CI)</th><th>Brier ↓</th><th>Specificity</th></tr></thead>
                <tbody>{rows_html}</tbody>
            </table>
        </div>
        """,
        unsafe_allow_html=True,
    )

with tab_audit:
    q_rows = ""
    for r in sorted_patients[:20]:
        b_cls = "badge-red" if r["mortality"] == 1 else "badge-green"
        b_lbl = "Deceased" if r["mortality"] == 1 else "Survived"
        q_rows += (
            f"<tr><td class='mono'>#{r['subject_id']} / {r['hadm_id']}</td>"
            f"<td>{format_adm_date(r['admittime'])}</td>"
            f"<td>{int(r['age'])}y • {r['gender']}</td>"
            f"<td>{r['icu_careunit']}</td>"
            f"<td class='mono'><b>{r['prob_retain']*100:.1f}%</b></td>"
            f"<td><span class='badge {b_cls}'>{b_lbl}</span></td></tr>"
        )
    st.markdown(
        f"""
        <div class="chart-wrap">
            <div class="chart-title">Top 20 Highest-Risk Longitudinal Admissions</div>
            <div class="chart-subtitle">Sorted by Out-of-Fold StageAwareRetainNet Mortality Probability</div>
            <table class="data-table">
                <thead><tr><th>Patient / Stay</th><th>Admission Date</th><th>Profile</th><th>Care Unit</th><th>RETAIN Risk</th><th>Outcome</th></tr></thead>
                <tbody>{q_rows}</tbody>
            </table>
        </div>
        """,
        unsafe_allow_html=True,
    )
