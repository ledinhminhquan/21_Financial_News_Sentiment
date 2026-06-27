"""Generate the submission report.pdf for the finsent (Financial News Sentiment) system.

A 10-15 page report covering every Section-I deliverable: problem & use cases, data (Financial
PhraseBank + synthetic), the FinBERT classifier + baselines, the agent (D1-D5), the evaluation
(Accuracy/Macro-F1/ECE + the market-correlation recovery), deployment, continual learning &
monitoring, privacy & robustness, and ethics (NOT investment advice). Live numbers come from
``run_dir()`` artifacts; missing metrics degrade to placeholders.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..config import AppConfig, run_dir
from ..logging_utils import get_logger, utc_now_iso
from . import charts as charts_mod
from .artifact_loader import (base_model, has_eval, headline, latency, load_artifacts, market_check,
                              model_name, model_version, read_doc, sys_metric)

logger = get_logger(__name__)

_SUBTITLE = ("Classify the sentiment of financial news (positive / negative / neutral), aggregate it into a "
             "sentiment-index time series, detect shifts, and CORRELATE it with a stock-index return series - "
             "observationally, with statistical-significance gating. A FinBERT classifier is the trainable core "
             "(vs TF-IDF + lexicon baselines); a deterministic agent (D1-D5) abstains on low-confidence articles "
             "and reports a correlation only when it is meaningful. NOT investment advice.")

_SECTIONS = [
    ("1. Problem Definition & Use Cases", "problem_definition.md"),
    ("2. Data (Financial PhraseBank + Synthetic)", "data_description.md"),
    ("3. System Architecture", "architecture.md"),
    ("4. Model Selection (FinBERT + Baselines)", "model_selection.md"),
    ("5. Agent Architecture (Decisions D1-D5)", "agent_architecture.md"),
    ("6. Sentiment & Correlation Evaluation", "sentiment_evaluation.md"),
    ("7. Deployment", "deployment.md"),
    ("8. Continual Learning & Monitoring", "continual_learning_monitoring.md"),
    ("9. Data Privacy & Robustness", "privacy_robustness.md"),
    ("10. Ethics & Responsible AI", "ethics_statement.md"),
]


def _pct(v, scale=100.0):
    return (f"{v*scale:.1f}%" if isinstance(v, (int, float)) and not isinstance(v, bool) else "-")


def _builtin_sections(cfg: AppConfig, arts: Dict[str, Any]) -> Dict[str, str]:
    acc = sys_metric(arts, "model", "accuracy")
    f1 = sys_metric(arts, "model", "macro_f1")
    maj = sys_metric(arts, "majority", "macro_f1")
    mk = market_check(arts)
    if acc is not None:
        res_line = (f"In the latest eval the classifier reaches Accuracy **{_pct(acc)}**, Macro-F1 **{_pct(f1)}** "
                    f"(vs majority Macro-F1 **{_pct(maj)}**); the agent "
                    + ("**recovers** the sentiment->return lead-lag " if mk.get("detects_real_corr") else "evaluates the correlation ")
                    + ("and the β=0 control correctly reports **no correlation**." if mk.get("control_abstains") else "."))
    else:
        res_line = "Run `finsent evaluate` to populate the live numbers here."
    return {
        "problem_definition.md": f"""
## What it does
Classify the sentiment of **financial news** (positive / negative / neutral), **aggregate** it into a
daily/weekly **sentiment index**, detect **shifts**, and **correlate** that index with a stock-index
return series - as an **observational, historical** analysis. The only trained component is the
sentiment classifier; the aggregation + correlation are algorithmic.

## The job-to-be-done
- **Media-tone monitoring:** track the mood of financial coverage over time without reading every story.
- **Research dashboards:** see the positive/negative/neutral mix and any sentiment-vs-market relationship.

## Why an agent over a plain classifier
The value-add: **calibrated abstention** on low-confidence articles (overconfidence in finance is
dangerous), **temporal aggregation + shift detection**, and a **significance-gated** market-correlation
lens that reports a relationship only when it is statistically meaningful - never a hallucinated signal.

## Success metrics
- **Technical:** Accuracy + **Macro-F1** (imbalanced) + **ECE** (calibration); the agent recovers a real
  correlation and abstains on a no-signal control.
- **Important:** this is **NOT** investment advice, a prediction, or a trading signal.
{res_line}
""",
        "model_selection.md": f"""
## The trainable core
- **`{base_model(arts)}`** (FinBERT, 3-class; ⚠️ Apache upstream but no license on its HF card) fine-tuned
  to a FIXED head **0=negative, 1=neutral, 2=positive**. **Load-bearing gotcha:** per-model `id2label`
  differs (FinBERT is positive-first, finbert-tone is neutral-first) - predictions are mapped by **label
  NAME, never by index**. Fallback `distilbert-base-uncased`; zero-shot reference
  `mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis` (Apache).

## The baselines (the proposal's comparison)
- **TF-IDF + logistic regression** (sklearn; also the offline core), a finance **lexicon** baseline
  (Loughran-McDonald style), **majority** (always neutral - the imbalance floor), and **random**.
{res_line}
""",
        "agent_architecture.md": f"""
## FSM
A deterministic finite-state machine; every tool returns a uniform dict and every transition is traced.
States: `ingest -> classify -> abstain -> aggregate -> correlate`. An optional LLM **brain**
(`{cfg.agent.llm_model}`, OFF by default) only adds a neutral one-sentence gloss - it never gives
investment advice or changes any label / index / verdict, and the default runs with **zero paid API calls**.

## Five decisions (each acts on an intermediate artifact)
- **D1 - ingest gate.** Require >= {cfg.agent.min_articles} valid dated articles.
- **D2 - classify.** Per-article sentiment + confidence + top-2 margin.
- **D3 - calibrated abstention.** Drop articles below confidence {cfg.agent.abstain_min_conf} / margin
  {cfg.agent.abstain_min_margin} from the index (overconfidence in finance is dangerous).
- **D4 - aggregate + shift.** Build the daily/weekly index, gate on coverage, detect z-score shifts.
- **D5 - market correlation.** Pearson + lead-lag; **report a correlation only if it is significant**
  (|r| >= {cfg.market.min_abs_corr}, p < {cfg.market.significance_alpha}), else "no meaningful correlation".
""",
        "sentiment_evaluation.md": f"""
## Metrics
**Classification:** Accuracy + **Macro-F1** (headline; imbalanced 3-class) + per-class P/R/F1 +
weighted-F1 + confusion + **ECE** (calibration). **Correlation:** Pearson r + p + lead-lag best-lag.
**Agent:** does it RECOVER the baked-in sentiment->return lead-lag on the real-signal synthetic, and
does the **β=0 control** correctly report *no correlation* (the false-positive guard).

## Baselines
- TF-IDF + logistic regression, a finance lexicon, majority (neutral), random.
{res_line}
""",
    }


def _esc(s: str) -> str:
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"`(.+?)`", r"<font face='Courier'>\1</font>", s)
    s = s.replace("&", "&amp;").replace("<b>", "\x00b\x00").replace("</b>", "\x00/b\x00")
    s = s.replace("<font face='Courier'>", "\x00f\x00").replace("</font>", "\x00/f\x00")
    s = s.replace("<", "&lt;").replace(">", "&gt;")
    s = (s.replace("\x00b\x00", "<b>").replace("\x00/b\x00", "</b>")
          .replace("\x00f\x00", "<font face='Courier'>").replace("\x00/f\x00", "</font>"))
    return s


def _md_to_flowables(md: str, styles, max_lines: int = 300):
    from reportlab.platypus import Paragraph, Preformatted, Spacer
    flow, lines, in_code, code, bullet = [], md.splitlines()[:max_lines], False, [], []

    def flush():
        nonlocal bullet
        for b in bullet:
            flow.append(Paragraph("- " + _esc(b), styles["Body"]))
        bullet = []

    for ln in lines:
        if ln.strip().startswith("```"):
            if in_code:
                flow.append(Preformatted("\n".join(code), styles["Code"])); code = []
            in_code = not in_code
            continue
        if in_code:
            code.append(ln); continue
        s = ln.rstrip()
        if not s:
            flush(); flow.append(Spacer(1, 5)); continue
        if s.startswith("#"):
            flush()
            level = len(s) - len(s.lstrip("#"))
            flow.append(Paragraph(_esc(s.lstrip("#").strip()), styles["H2" if level <= 2 else "H3"]))
        elif s.lstrip().startswith(("- ", "* ")):
            bullet.append(s.lstrip()[2:])
        else:
            flush(); flow.append(Paragraph(_esc(s), styles["Body"]))
    flush()
    return flow


def _results_table(arts: Dict[str, Any], styles):
    from reportlab.lib import colors
    from reportlab.platypus import Paragraph, Spacer, Table, TableStyle

    flow = [Paragraph("Results - sentiment classification", styles["H3"])]
    if has_eval(arts):
        rows = [["System", "Accuracy", "Macro-F1", "ECE"]]
        for name in ("model", "lexicon", "majority", "random"):
            rows.append([name, _pct(sys_metric(arts, name, "accuracy")), _pct(sys_metric(arts, name, "macro_f1")),
                         f"{sys_metric(arts, name, 'ece'):.3f}" if sys_metric(arts, name, "ece") is not None else "-"])
    else:
        rows = [["System", "Accuracy", "Macro-F1", "ECE"], ["run `evaluate`", "-", "-", "-"]]
    t = Table(rows, hAlign="LEFT", colWidths=[120, 90, 90, 70])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2b6cb0")),
                           ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                           ("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 9),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef3f8")])]))
    mk = market_check(arts)
    flow += [t, Spacer(1, 6)]
    if mk:
        rs = mk.get("real_signal", {})
        flow.append(Paragraph(
            f"Market-correlation check: the agent {'RECOVERS' if mk.get('detects_real_corr') else 'evaluates'} the "
            f"sentiment->return lead-lag (best lag {rs.get('best_lag')}, r={rs.get('best_r')}); the "
            f"beta=0 control {'correctly reports NO correlation' if mk.get('control_abstains') else 'is evaluated'}. "
            "Observational only - not a trading signal.", styles["Body"]))
    lat = latency(arts, "p50")
    if lat is not None:
        flow.append(Paragraph(f"Agent latency: per-batch p50 ~ {lat:.0f} ms (p95 ~ {latency(arts,'p95') or 0:.0f} ms).",
                              styles["Body"]))
    flow.append(Spacer(1, 8))
    return flow


def generate_report(cfg: AppConfig, title: Optional[str] = None, author: Optional[str] = None,
                    out_path: Optional[str] = None) -> str:
    title = title or cfg.project_title
    author = author or cfg.author
    arts = load_artifacts(cfg)
    out = Path(out_path) if out_path else run_dir() / "report" / "report.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    builtins = _builtin_sections(cfg, arts)

    def section_md(fname: str) -> str:
        doc = read_doc(fname)
        if doc.strip():
            lines = doc.splitlines()
            return "\n".join(lines[:46]) if len(lines) > 46 else doc
        return builtins.get(fname, "")

    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import cm
        from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer)
    except Exception as exc:
        logger.warning("reportlab unavailable (%s); writing markdown report", exc)
        md = f"# {title}\n\n{author} (Student {cfg.student_id})\n\n{_SUBTITLE}\n\n"
        for hd, fn in _SECTIONS:
            md += f"\n\n# {hd}\n" + section_md(fn)
        alt = out.with_suffix(".md")
        alt.write_text(md, encoding="utf-8")
        return str(alt)

    base = getSampleStyleSheet()
    styles = {
        "Title": ParagraphStyle("T", parent=base["Title"], fontSize=21, leading=25),
        "H2": ParagraphStyle("H2", parent=base["Heading2"], textColor="#1a365d", spaceBefore=10),
        "H3": ParagraphStyle("H3", parent=base["Heading3"], textColor="#2b6cb0"),
        "Body": ParagraphStyle("B", parent=base["BodyText"], fontSize=9.5, leading=13),
        "Code": ParagraphStyle("C", parent=base["Code"], fontSize=7.5, leading=9, backColor="#f4f6f8"),
        "Meta": ParagraphStyle("M", parent=base["BodyText"], fontSize=11, leading=15),
    }
    try:
        built = dict(charts_mod.build_all(arts, out.parent / "charts", cfg=cfg))
    except Exception as exc:
        logger.info("charts skipped (%s)", exc)
        built = {}

    story: List[Any] = [
        Spacer(1, 5 * cm), Paragraph(title, styles["Title"]), Spacer(1, 1 * cm),
        Paragraph(f"<b>{author}</b> - Student {cfg.student_id}", styles["Meta"]),
        Paragraph("NLP in Industry - Final Assignment (P21, custom project)", styles["Meta"]),
        Paragraph(_SUBTITLE, styles["Meta"]),
        Paragraph("<b>Disclaimer:</b> observational / historical analysis only - NOT investment advice, a "
                  "prediction, or a trading signal; correlation does not imply causation.", styles["Body"]),
        Paragraph(f"Generated {utc_now_iso()}", styles["Body"]),
        Paragraph(f"Classifier: <b>{model_version(arts)}</b> (eval model {model_name(arts)}, base {base_model(arts)})",
                  styles["Body"]),
    ]
    story.append(PageBreak())
    story += _results_table(arts, styles)
    for name in ("macro_f1", "timeline", "quality"):
        if name in built:
            story += [Image(str(built[name]), width=13 * cm, height=6.6 * cm), Spacer(1, 6)]
    story.append(PageBreak())

    for heading, fname in _SECTIONS:
        story.append(Paragraph(heading, styles["H2"]))
        story += _md_to_flowables(section_md(fname), styles)
        story.append(Spacer(1, 10))

    try:
        SimpleDocTemplate(str(out), pagesize=A4, topMargin=1.6 * cm, bottomMargin=1.6 * cm,
                          leftMargin=1.8 * cm, rightMargin=1.8 * cm, title=title, author=author).build(story)
    except Exception as exc:
        logger.warning("reportlab build failed (%s); writing markdown report", exc)
        md = f"# {title}\n\n{author} (Student {cfg.student_id})\n\n{_SUBTITLE}\n\n"
        for hd, fn in _SECTIONS:
            md += f"\n\n# {hd}\n" + section_md(fn)
        alt = out.with_suffix(".md")
        alt.write_text(md, encoding="utf-8")
        return str(alt)
    logger.info("Report -> %s", out)
    return str(out)


__all__ = ["generate_report"]
