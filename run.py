"""CLI runner — headless validation (for CI, scheduled monitoring, or a quick smoke).

    python run.py --provider mock --cases data/test_cases.csv
    python run.py --provider openai --model gpt-4o-mini --judge gemini --judge-model gemini-2.5-flash
"""
from __future__ import annotations

import argparse

from genai_validator.config import Config
from genai_validator.providers.factory import build_provider
from genai_validator.report import generate_report
from genai_validator.runner import ValidationRunner, load_test_cases, persist


def main():
    ap = argparse.ArgumentParser(description="Run the GenAI validation suite.")
    ap.add_argument("--provider", default="mock")
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--judge", default=None, help="judge provider (default: same as provider)")
    ap.add_argument("--judge-model", default="gpt-4o-mini")
    ap.add_argument("--cases", default="data/test_cases.csv")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pdf", action="store_true")
    args = ap.parse_args()

    cfg = Config()
    cfg.provider.name = args.provider
    cfg.provider.model = args.model
    cfg.provider.judge_model = args.judge_model
    cfg.consistency.runs = args.runs

    mut = build_provider(args.provider, args.model, cfg)
    judge = build_provider(args.judge or args.provider, args.judge_model, cfg)
    runner = ValidationRunner(cfg, mut=mut, judge=judge)

    cases = load_test_cases(args.cases)
    if args.limit:
        cases = cases[: args.limit]

    print(f"Running {len(cases)} cases | MUT={mut.model} judge={judge.model} "
          f"embedder={type(runner.embedder).__name__}")
    result = runner.run(cases, progress=lambda i, n, t: None)
    g = result.governance
    print(f"\nOverall: {g['overall_band'].value}  score={g['overall_score']}")
    for d, v in g["dimensions"].items():
        print(f"  {d:14s} mean_risk={v['mean_risk']:.3f} n={v['n']}")
    print(f"Audit JSON: {persist(result)}")
    if args.pdf:
        print(f"PDF: {generate_report(result)}")


if __name__ == "__main__":
    main()
