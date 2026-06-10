# Local Setup — macOS (MacBook Air, Apple Silicon or Intel)

End-to-end setup to run the validator with a UI against real GPT + Gemini.

## 1. Prerequisites

```bash
# Check Python (need 3.10+). macOS ships an old one — install a clean version.
python3 --version

# If < 3.10, install via Homebrew:
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
brew install python@3.11 git
```

## 2. Clone the repo

```bash
git clone https://github.com/AS741614/Generative-AI-Risk-Assessment-Validation-Framework.git
cd Generative-AI-Risk-Assessment-Validation-Framework
```

## 3. Create a virtual environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # run this every new terminal session
python -m pip install --upgrade pip
```

## 4. Install

Two tiers. Start with the full install so the UI and real models work:

```bash
# Full prototype: engine + providers + local NLP models + dashboard + reporting
pip install -e ".[llm,nlp,app,dev]"
```

> First install pulls PyTorch (for sentence-transformers). On Apple Silicon this is
> a few hundred MB and a few minutes — normal. The app still runs before models finish
> downloading; it falls back to a lightweight embedder and tells you so in the UI.

## 5. Add your API keys

```bash
cp .env.example .env
```

Edit `.env`:

```
OPENAI_API_KEY=sk-...
GOOGLE_API_KEY=AIza...        # Gemini key (from Google AI Studio)
```

`.env` is gitignored — keys never leave your machine and are never committed.

## 6. Smoke test (no cost, no keys needed)

Proves the whole pipeline wires together using the mock provider:

```bash
pytest -q                                  # 13 tests, all offline
python run.py --provider mock --pdf        # full run on all 53 cases + PDF
```

You should see a governance roll-up and `reports/run_*.json` + `validation_report.pdf`.

## 7. Live run from the command line (uses real models)

```bash
# Cross-vendor judging: GPT under test, Gemini as the independent judge
python run.py --provider openai --model gpt-4o-mini \
              --judge gemini --judge-model gemini-2.0-flash \
              --limit 10 --pdf
```

Start with `--limit 10` to control spend, then remove it for the full suite.

## 8. Launch the dashboard (the UI)

```bash
streamlit run app.py
```

A browser tab opens at http://localhost:8501. In the sidebar:
- Provider = `openai`, model = `gpt-4o-mini`
- Judge provider = `gemini`, judge model = `gemini-2.0-flash`  (cross-vendor)
- Set consistency runs + temperatures, then **Run validation**.

Tabs: Model Overview · Hallucination · Consistency · Data Leakage · Governance · Report.
The Report tab generates and downloads the PDF.

## Cost control
- The response cache (`data/cache/`) means re-runs of identical prompts are free.
- Use a cheaper judge model and a small `--limit` while iterating.
- `mock` provider = zero cost for demos and screenshots.

## Optional — deploy a shareable demo (Google Cloud)
For a link you can show in an interview, the cheapest credible option is Cloud Run
(serverless container), NOT GKE/Kubernetes. A `Dockerfile` + `gcloud run deploy` is
enough. Ask and I'll generate the Dockerfile + deploy steps — but local + screenshots
are usually all an interview needs.

## Troubleshooting
| Symptom | Fix |
|---|---|
| `OPENAI_API_KEY not set` | You didn't `source .venv/bin/activate` or `.env` is missing the key |
| `google-genai not installed` | `pip install -e ".[llm]"` |
| Embedder shows `HashingEmbedder` | sentence-transformers not installed/finished; `pip install -e ".[nlp]"` |
| PyTorch slow to install | Normal on first run; subsequent installs are cached |
