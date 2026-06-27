"""Generate the submission slides.pptx (python-pptx) - ~12 concise slides for finsent.
Degrades to a Markdown outline if python-pptx is unavailable.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..config import AppConfig, run_dir
from ..logging_utils import get_logger
from . import charts as charts_mod
from .artifact_loader import load_artifacts, market_check, sys_metric

logger = get_logger(__name__)


def _pct(v):
    return f"{v*100:.1f}%" if isinstance(v, (int, float)) and not isinstance(v, bool) else "?"


def _slides(cfg: AppConfig, arts: Dict[str, Any]) -> List[Tuple[str, List[str]]]:
    acc = sys_metric(arts, "model", "accuracy")
    f1 = sys_metric(arts, "model", "macro_f1")
    maj = sys_metric(arts, "majority", "macro_f1")
    mk = market_check(arts)
    res = (f"Accuracy {_pct(acc)} / Macro-F1 {_pct(f1)} vs majority {_pct(maj)}"
           if acc is not None else "train + evaluate to populate results")
    corr = ("agent recovers the sentiment->return lead-lag; beta=0 control reports no correlation"
            if mk.get("detects_real_corr") and mk.get("control_abstains") else "market-correlation check (significance-gated)")
    return [
        ("Financial News Sentiment + Market Correlation",
         [f"{cfg.author} - Student {cfg.student_id}", "NLP in Industry - Final Assignment (custom P21)",
          "Classify financial-news sentiment -> aggregate over time -> correlate with the market",
          "FinBERT classifier + a 5-decision agent + a dashboard",
          "OBSERVATIONAL only - NOT investment advice"]),
        ("Business Problem & Motivation",
         ["Huge daily volume of financial news - manual reading is infeasible",
          "Auto-summarize the media TONE over time (positive/negative/neutral)",
          "Enhancement: relate the sentiment index to market moves (historical)",
          "Only the sentiment classifier is trained; aggregation + correlation are algorithmic"]),
        ("Proposed Solution",
         ["FinBERT-family sentiment classifier (vs TF-IDF + lexicon baselines)",
          "Aggregate per-article sentiment -> a daily/weekly index + shift detection",
          "Correlate the index with index returns (Pearson + lead-lag), significance-gated",
          "A dashboard: sentiment timeline + pos/neg/neu mix + market overlay"]),
        ("System Architecture",
         ["dated news -> classify (+confidence) -> abstain low-confidence",
          "-> aggregate into a sentiment index -> detect shifts",
          "-> market-correlate (observational, gated) -> report",
          "Runs fully offline (TF-IDF/lexicon + synthetic news+prices) for tests/CI"]),
        ("Data",
         ["Financial PhraseBank (takala/financial_phrasebank) - CC-BY-NC-SA-3.0 NON-COMMERCIAL (flagged)",
          "Flagged extras: twitter-financial-news (label-swapped), fiqa, Jean-Baptiste news",
          "Market prices: yfinance/Stooq/FRED/vnstock - redistribution-restricted, pull at runtime",
          "PRIMARY offline = synthetic news + a price series driven by sentiment (lead-lag known)"]),
        ("The Classifier + Baselines",
         ["Core: ProsusAI/finbert (FinBERT) fine-tuned, fixed 0=neg/1=neu/2=pos head",
          "GOTCHA: map predictions by label NAME (FinBERT is positive-first)",
          "Baselines: TF-IDF+LogReg, finance lexicon, majority (neutral), random",
          "Zero-shot ref: mrm8488/distilroberta (Apache)"]),
        ("Metrics",
         ["Accuracy + Macro-F1 (HEADLINE; imbalanced 3-class) + per-class + weighted-F1",
          "ECE (calibration - overconfidence in finance is dangerous)",
          "Correlation: Pearson r + p + lead-lag best-lag",
          "Agent: recovers the real lead-lag; the beta=0 control reports no correlation"]),
        ("The 5-Decision Agent",
         ["D1 ingest gate - D2 per-article classify",
          "D3 CALIBRATED ABSTENTION (drop low-confidence articles)",
          "D4 aggregate + coverage gate + shift detection",
          "D5 market-correlate with SIGNIFICANCE GATING (no hallucinated signal)"]),
        ("Evaluation Results",
         [res, corr,
          "vs TF-IDF / lexicon / majority / random baselines",
          "Abstention + aggregation + shift + significance-gated correlation = value-add"]),
        ("Deployment Overview",
         ["FastAPI POST /analyze (news -> sentiment + index + shifts + correlation + disclaimer)",
          "Gradio DASHBOARD (sentiment timeline + pos/neg/neu + market overlay)",
          "Docker + HF Space; offline TF-IDF/lexicon + synthetic prices on CPU",
          "Every response carries the NOT-investment-advice disclaimer"]),
        ("Continual Learning, Monitoring & Ethics",
         ["Monitor: abstain rate + mean index + shift frequency + mean correlation r",
          "The sentiment->return link is NON-STATIONARY -> re-estimate, never assume",
          "Ethics: OBSERVATIONAL only, NOT investment advice; correlation != causation",
          "Calibration + abstention so low-confidence is never shown as certain"]),
        ("Key Takeaways & Future Work",
         ["A calibrated, abstaining, significance-gated financial-sentiment pipeline",
          "Classifier beats majority/random; the agent recovers a real correlation + rejects a fake one",
          "Future: real news streams, Vietnamese (PhoBERT), event-study windows",
          "Future: richer market data, Granger tests (descriptive), regime-aware correlation"]),
    ]


def generate_slides(cfg: AppConfig, title: Optional[str] = None, author: Optional[str] = None,
                    out_path: Optional[str] = None) -> str:
    arts = load_artifacts(cfg)
    out_path = Path(out_path) if out_path else run_dir() / "report" / "slides.pptx"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    slides = _slides(cfg, arts)
    try:
        from pptx import Presentation
        from pptx.dml.color import RGBColor
        from pptx.util import Inches, Pt
    except Exception as exc:
        logger.warning("python-pptx unavailable (%s); writing markdown outline", exc)
        md = "\n\n".join(f"## {t}\n" + "\n".join(f"- {b}" for b in bs) for t, bs in slides)
        alt = out_path.with_suffix(".md")
        alt.write_text(md, encoding="utf-8")
        return str(alt)

    try:
        chart = charts_mod.macro_f1_chart(arts, run_dir() / "report" / "slide_macro_f1.png")
    except Exception:
        chart = None
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    accent = RGBColor(0x2B, 0x6C, 0xB0)
    for i, (t, bullets) in enumerate(slides):
        slide = prs.slides.add_slide(blank)
        bar = slide.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(1.1))
        bar.fill.solid(); bar.fill.fore_color.rgb = accent; bar.line.fill.background()
        tf = bar.text_frame; tf.text = t
        tf.paragraphs[0].font.size = Pt(26); tf.paragraphs[0].font.bold = True
        tf.paragraphs[0].font.color.rgb = RGBColor(255, 255, 255)
        body = slide.shapes.add_textbox(Inches(0.6), Inches(1.5),
                                        Inches(8.3 if (i == 8 and chart) else 12), Inches(5.4))
        bt = body.text_frame; bt.word_wrap = True
        for j, bp in enumerate(bullets):
            p = bt.paragraphs[0] if j == 0 else bt.add_paragraph()
            p.text = "-  " + bp; p.font.size = Pt(19); p.space_after = Pt(9)
        if i == 8 and chart:
            slide.shapes.add_picture(str(chart), Inches(8.9), Inches(1.7), width=Inches(4.0))
        foot = slide.shapes.add_textbox(Inches(0.4), Inches(7.0), Inches(12.5), Inches(0.4))
        foot.text_frame.text = f"{title or cfg.project_title} - {author or cfg.author} ({cfg.student_id})"
        foot.text_frame.paragraphs[0].font.size = Pt(9)
    prs.save(str(out_path))
    logger.info("Slides -> %s", out_path)
    return str(out_path)


__all__ = ["generate_slides"]
