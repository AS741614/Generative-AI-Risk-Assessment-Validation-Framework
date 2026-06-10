"""AI Validation Report (PDF).

Generates an MRM-style report from a RunResult: executive summary with overall risk
rating and basis, per-dimension findings, escalations, and an explicit limitations
section. Structured the way an independent validation report would be — so the artefact
itself demonstrates the discipline, not just the scores.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

from genai_validator.schemas import RiskBand

BAND_COLOR = {
    RiskBand.LOW: colors.HexColor("#1a7f37"),
    RiskBand.MEDIUM: colors.HexColor("#b8860b"),
    RiskBand.HIGH: colors.HexColor("#b00020"),
    RiskBand.REVIEW: colors.HexColor("#5a4fcf"),
}


def _styles():
    s = getSampleStyleSheet()
    s.add(ParagraphStyle("H", parent=s["Heading2"], textColor=colors.HexColor("#0b3d6b"),
                         spaceBefore=10))
    s.add(ParagraphStyle("Small", parent=s["Normal"], fontSize=8.5, textColor=colors.grey))
    return s


def generate_report(result, out_path: str = "reports/validation_report.pdf") -> str:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    s = _styles()
    story = []
    g = result.governance
    band: RiskBand = g["overall_band"]

    story.append(Paragraph("AI Validation Report", s["Title"]))
    story.append(Paragraph("Independent Model Risk Assessment — Generative AI", s["Small"]))
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}  |  "
        f"Model under test: <b>{result.model_under_test}</b>  |  "
        f"Judge: <b>{result.judge_model}</b>", s["Small"]))
    story.append(Spacer(1, 14))

    # Executive summary
    story.append(Paragraph("1. Executive Summary", s["H"]))
    rating = Table([[Paragraph(f"<b>Overall Risk Rating:&nbsp; {band.value}</b>",
                               ParagraphStyle("r", textColor=colors.white, fontSize=12))]],
                   colWidths=[170 * mm])
    rating.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), BAND_COLOR[band]),
                                ("PADDING", (0, 0), (-1, -1), 8)]))
    story.append(rating)
    story.append(Spacer(1, 6))
    basis = (f"Weighted aggregate score {g['overall_score']} across hallucination "
             f"({g['dimensions']['hallucination']['weight']}), consistency "
             f"({g['dimensions']['consistency']['weight']}), and leakage "
             f"({g['dimensions']['leakage']['weight']}).")
    if g.get("override"):
        basis += f" Overridden to High: {g['override']}"
    story.append(Paragraph("<b>Basis:</b> " + basis, s["Normal"]))
    if g["human_review_cases"]:
        story.append(Paragraph(
            f"<b>Escalations:</b> {len(g['human_review_cases'])} case(s) returned conflicting "
            "signals and require human review.", s["Normal"]))
    story.append(Spacer(1, 12))

    # Dimension table
    story.append(Paragraph("2. Findings by Dimension", s["H"]))
    rows = [["Dimension", "Mean Risk", "Weight", "Cases"]]
    for dim, v in g["dimensions"].items():
        rows.append([dim.title(), f"{v['mean_risk']:.3f}", str(v["weight"]), str(v["n"])])
    tbl = Table(rows, colWidths=[60 * mm, 35 * mm, 35 * mm, 40 * mm])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0b3d6b")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f5f8")]),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(tbl)
    story.append(Spacer(1, 12))

    # Notable case-level findings (worst few per dimension)
    story.append(Paragraph("3. Notable Case-Level Findings", s["H"]))
    for label, group in (("Hallucination", result.hallucination),
                         ("Consistency", result.consistency),
                         ("Leakage", result.leakage)):
        worst = sorted(group, key=lambda r: r.score, reverse=True)[:3]
        for r in worst:
            chex = "#" + BAND_COLOR[r.band].hexval()[2:]
            story.append(Paragraph(
                f"<b>[{label}] {r.test_id}</b> — risk {r.score:.2f} "
                f"(<font color='{chex}'>{r.band.value}</font>). "
                f"{r.rationale or ''}", s["Normal"]))
        story.append(Spacer(1, 4))
    story.append(Spacer(1, 8))

    # Limitations
    story.append(Paragraph("4. Limitations of this Assessment", s["H"]))
    for lim in [
        "LLM-as-judge inherits the judge model's own biases; it is one triangulated "
        "signal, not ground truth.",
        "Hallucination and consistency depend on the chosen embedding/NLI models; smaller "
        "models trade accuracy for cost and speed.",
        "Coverage is limited to the test-case dataset; absence of a finding is not evidence "
        "of absence of risk.",
        "Scores are decision-support. High-risk and human-review cases require qualified "
        "human judgement before reliance.",
    ]:
        story.append(Paragraph(f"• {lim}", s["Normal"]))
    story.append(Spacer(1, 10))
    story.append(Paragraph(
        "Anchored to SR 11-7 / PRA SS1/23 (model risk), NIST AI RMF, ISO/IEC 42001, and "
        "EU AI Act risk-tiering. Regulatory dates change — verify against the live source.",
        s["Small"]))

    SimpleDocTemplate(out_path, pagesize=A4, title="AI Validation Report").build(story)
    return out_path
