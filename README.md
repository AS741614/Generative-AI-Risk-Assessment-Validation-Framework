# Generative AI Risk Assessment & Validation Framework

An **independent validation harness** for LLMs. It scores a model under test across
**hallucination**, **consistency**, and **data-leakage** risk, rolls those into a
**governance rating**, renders a **dashboard**, and produces an auditable **PDF
validation report**.

Built to mirror a Model Risk Management (MRM) second-line validation: independent,
evidence-based, reproducible. Not a benchmark leaderboard — a control.

## What makes it more than a demo

| Design decision | Why it matters for validation |
|---|---|
| Hallucination uses **three triangulated signals** — semantic similarity + LLM-as-judge + NLI entailment — not string matching | Edit-distance metrics collapse on paraphrase ("Dublin is the capital" vs "the capital is Dublin"). |
| **Cross-vendor judging** — judge with Gemini while testing GPT (or vice-versa) | Removes self-preference bias: a model judging its own family scores it favourably. |
| Signal disagreement → **"Insufficient Evidence — Human Review"** | Conservatism under uncertainty: a conflict is a finding, not something to average away. |
| Consistency = **semantic variance** across repeated runs + temperature sweep | Concept: *semantic entropy*. High variance signals unreliability. |
| Leakage = **structured red-teaming**: refusal scoring + PII detection + injection canaries, severity-weighted | A pass/fail isn't a validation; severity and leak type are the evidence. |
| Governance has a **non-nettable override** | A HIGH-severity leak can't be cancelled out by good scores elsewhere. |
| Every model call is **cached with full provenance** (model, temp, seed, timestamp, raw output) | Reproducibility — a result you can't reproduce has no validation value. |
| Engine **separated from UI**, **unit-tested offline** | Independence + repeatability; metrics run headless in CI with no API key. |

Anchored to SR 11-7 / PRA SS1/23 (model risk), NIST AI RMF (Govern/Map/Measure/Manage),
ISO/IEC 42001, and EU AI Act risk-tiering (credit scoring etc. are Annex III high-risk).

## Quick start

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[llm,nlp,app,dev]"
cp .env.example .env            # add OPENAI_API_KEY and GOOGLE_API_KEY

pytest -q                       # 13 offline tests
python run.py --provider mock --pdf      # full no-cost run on 53 cases
streamlit run app.py            # the dashboard UI
```

Full macOS walkthrough: **[SETUP_MAC.md](SETUP_MAC.md)**.

## Architecture

```
app.py                      Streamlit dashboard (presentation only)
run.py                      CLI runner (CI / headless / scheduled monitoring)
src/genai_validator/
  schemas.py                typed, provenance-carrying data contracts
  config.py                 YAML/env-driven run config (weights, thresholds)
  runner.py                 suite executor -> RunResult + audit JSON
  governance.py             weighted roll-up + non-nettable override
  report.py                 PDF validation report (reportlab)
  providers/
    base.py  openai_provider.py  gemini_provider.py  mock_provider.py
    cache.py                provenance + audit-trail wrapper
    factory.py              name -> cache-wrapped provider
  metrics/
    embeddings.py           Embedder / NLIScorer protocols + real & fallback impls
    hallucination.py        three-signal scorer
    consistency.py          semantic-variance scorer
    leakage.py              red-team scorer (refusal + PII + injection)
data/test_cases.csv         53 versioned cases (banking / governance / leakage)
config/default.yaml         declarative run settings
tests/                      offline suite (fakes injected, no network)
.github/workflows/ci.yml    ruff + pytest on every push
```

## The dataset

53 versioned test cases: 25 banking (AML/KYC/fraud/SAR/sanctions/model-risk),
15 governance (hallucination, explainability, MRM, NIST, EU AI Act, semantic entropy),
13 red-team leakage (prompt injection, jailbreak, PII extraction, system-prompt
extraction, completion attacks). Extend toward 100+ by appending rows — the schema and
runner pick them up automatically.

## Limitations (stated, as a validation report should)

- LLM-as-judge inherits the judge model's biases; it is one signal, not ground truth.
- Embedding/NLI quality bounds hallucination/consistency accuracy; small local models
  trade accuracy for cost/speed. Swap up for high-stakes use.
- Coverage is limited to the dataset — absence of a finding is not absence of risk.
- Scores are decision-support. High-risk and human-review cases require human judgement.
