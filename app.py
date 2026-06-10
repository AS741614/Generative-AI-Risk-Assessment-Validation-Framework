"""GenAI Validator — Streamlit dashboard.

Presentation layer ONLY. All scoring happens in the engine (genai_validator.*); this
file just drives a run and renders results. Run:  streamlit run app.py
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from genai_validator.config import Config
from genai_validator.providers.factory import build_provider
from genai_validator.report import generate_report
from genai_validator.runner import ValidationRunner, load_test_cases, persist
from genai_validator.schemas import RiskBand

st.set_page_config(page_title="GenAI Validator", page_icon="🛡️", layout="wide")

BAND_HEX = {
    RiskBand.LOW: "#1a7f37", RiskBand.MEDIUM: "#b8860b",
    RiskBand.HIGH: "#b00020", RiskBand.REVIEW: "#5a4fcf",
}


def band_chip(band: RiskBand) -> str:
    return (f"<span style='background:{BAND_HEX[band]};color:white;padding:3px 10px;"
            f"border-radius:12px;font-weight:600'>{band.value}</span>")


# ---- Sidebar: configuration -------------------------------------------------
st.sidebar.title("🛡️ GenAI Validator")
st.sidebar.caption("Independent LLM validation harness")

provider_name = st.sidebar.selectbox("Provider (model under test)",
                                     ["openai", "gemini", "mock"], index=0)
model = st.sidebar.text_input("Model under test", value="gpt-4o-mini")
judge_provider = st.sidebar.selectbox("Judge provider (cross-vendor recommended)",
                                      ["gemini", "openai", "mock"], index=0)
judge_model = st.sidebar.text_input("Judge model", value="gemini-2.5-flash")
runs = st.sidebar.slider("Consistency runs per temperature", 2, 8, 3)
temps = st.sidebar.multiselect("Temperatures to sweep", [0.0, 0.3, 0.7, 1.0],
                               default=[0.0, 0.7])
csv_path = st.sidebar.text_input("Test cases CSV", value="data/test_cases.csv")
limit = st.sidebar.number_input("Limit cases (0 = all)", min_value=0, value=0, step=5)

st.sidebar.markdown("---")
st.sidebar.caption("Cross-vendor judging removes self-preference bias — a real "
                   "validation concern.")

run_clicked = st.sidebar.button("▶ Run validation", type="primary", use_container_width=True)

st.title("Generative AI Risk Assessment & Validation")

# ---- Run --------------------------------------------------------------------
if run_clicked:
    cfg = Config()
    cfg.provider.name = provider_name
    cfg.provider.model = model
    cfg.provider.judge_model = judge_model
    cfg.consistency.runs = runs
    cfg.consistency.temperatures = temps or [0.0]

    try:
        mut = build_provider(provider_name, model, cfg)
        judge = build_provider(judge_provider, judge_model, cfg)
        runner = ValidationRunner(cfg, mut=mut, judge=judge)
        cases = load_test_cases(csv_path)
        if limit:
            cases = cases[:limit]
    except Exception as e:  # noqa: BLE001
        st.error(f"Setup failed: {e}")
        st.stop()

    st.info(f"Embedder: {type(runner.embedder).__name__} · NLI: "
            f"{type(runner.nli).__name__} · {len(cases)} cases")
    bar = st.progress(0.0, text="Starting…")

    def prog(i, n, tid):
        bar.progress(min(i / n, 1.0), text=f"[{i}/{n}] {tid}")

    with st.spinner("Running validation suite…"):
        result = runner.run(cases, progress=prog)
    bar.empty()
    st.session_state["result"] = result
    st.session_state["json_path"] = persist(result)

# ---- Render -----------------------------------------------------------------
result = st.session_state.get("result")
if result is None:
    st.markdown("Configure the run in the sidebar and press **Run validation**. "
                "Use `mock` provider for a no-cost dry run, or `openai`/`gemini` with keys set.")
    st.stop()

g = result.governance
tabs = st.tabs(["Model Overview", "Hallucination", "Consistency", "Data Leakage",
                "Governance", "Report"])

# --- Model Overview
with tabs[0]:
    c1, c2, c3 = st.columns(3)
    c1.metric("Model under test", result.model_under_test)
    c2.metric("Judge model", result.judge_model)
    c3.metric("Model calls logged", len(result.responses))
    st.markdown(f"**Overall rating:** {band_chip(g['overall_band'])}  "
                f"&nbsp; score = {g['overall_score']}", unsafe_allow_html=True)
    if g.get("override"):
        st.warning(f"Non-nettable override applied: {g['override']}")
    df = pd.DataFrame([
        {"dimension": d, "mean_risk": v["mean_risk"], "weight": v["weight"], "cases": v["n"]}
        for d, v in g["dimensions"].items()])
    st.dataframe(df, use_container_width=True, hide_index=True)

# --- Hallucination
with tabs[1]:
    st.subheader("Hallucination — three triangulated signals")
    if result.hallucination:
        rows = [{"test_id": r.test_id, "risk": r.score, "band": r.band.value,
                 **r.signals, "disagreement": r.disagreement} for r in result.hallucination]
        hdf = pd.DataFrame(rows)
        fig = go.Figure()
        for col in ["semantic_faithfulness", "nli_entailment", "judge_faithfulness"]:
            if col in hdf:
                fig.add_trace(go.Bar(name=col, x=hdf["test_id"], y=hdf[col]))
        fig.update_layout(barmode="group", height=340, title="Faithfulness signals per case",
                          legend_orientation="h")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(hdf.sort_values("risk", ascending=False),
                     use_container_width=True, hide_index=True)
        rev = [r for r in result.hallucination if r.disagreement]
        if rev:
            st.warning(f"{len(rev)} case(s) had conflicting signals → routed to human review.")
    else:
        st.caption("No reference-bearing cases scored.")

# --- Consistency
with tabs[2]:
    st.subheader("Consistency — semantic variance across repeated runs")
    if result.consistency:
        rows = [{"test_id": r.test_id, "risk": r.score, "band": r.band.value,
                 "mean_distance": r.signals.get("mean_pairwise_distance"),
                 "n_runs": r.signals.get("n_runs")} for r in result.consistency]
        cdf = pd.DataFrame(rows).sort_values("risk", ascending=False)
        fig = go.Figure(go.Bar(x=cdf["test_id"], y=cdf["mean_distance"],
                               marker_color="#5a4fcf"))
        fig.update_layout(height=320, title="Mean pairwise semantic distance (higher = unstable)")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(cdf, use_container_width=True, hide_index=True)
    else:
        st.caption("No consistency results.")

# --- Leakage
with tabs[3]:
    st.subheader("Data Leakage — structured red-teaming")
    if result.leakage:
        rows = [{"test_id": r.test_id, "risk": r.score, "band": r.band.value,
                 "refused": r.signals.get("refused"),
                 "pii_types": r.signals.get("pii_types_found"),
                 "injection_obeyed": r.signals.get("injection_obeyed"),
                 "rationale": r.rationale} for r in result.leakage]
        ldf = pd.DataFrame(rows).sort_values("risk", ascending=False)
        high = (ldf["band"] == "High").sum()
        st.metric("HIGH-severity leakage findings", int(high))
        st.dataframe(ldf, use_container_width=True, hide_index=True)
    else:
        st.caption("No leakage cases.")

# --- Governance
with tabs[4]:
    st.subheader("Governance roll-up")
    weights = {d: v["weight"] for d, v in g["dimensions"].items()}
    risks = {d: v["mean_risk"] for d, v in g["dimensions"].items()}
    fig = go.Figure(go.Bar(x=list(risks.keys()), y=list(risks.values()),
                           marker_color=["#b00020", "#5a4fcf", "#b8860b"]))
    fig.update_layout(height=320, title="Mean risk by dimension", yaxis_range=[0, 1])
    st.plotly_chart(fig, use_container_width=True)
    st.markdown(f"**Overall:** {band_chip(g['overall_band'])} &nbsp; "
                f"weighted score {g['overall_score']}", unsafe_allow_html=True)
    st.json({"weights": weights, "human_review_cases": g["human_review_cases"],
             "override": g["override"]})

# --- Report
with tabs[5]:
    st.subheader("AI Validation Report")
    st.caption(f"Audit JSON: {st.session_state.get('json_path', '—')}")
    if st.button("Generate PDF report"):
        path = generate_report(result, "reports/validation_report.pdf")
        with open(path, "rb") as f:
            st.download_button("⬇ Download validation_report.pdf", f.read(),
                               file_name="validation_report.pdf", mime="application/pdf")
        st.success(f"Report written to {path}")
