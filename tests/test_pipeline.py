"""Offline tests for the finsent pipeline: synth, lexicon, aggregation, correlation, agent, eval."""

from __future__ import annotations

import pytest


# ---- synthetic generator + lexicon ------------------------------------------------------------

def test_make_dataset_deterministic(cfg):
    from finsent.data.synth_news import make_dataset
    a = make_dataset(cfg)
    b = make_dataset(cfg)
    assert [n.text for n in a.news] == [n.text for n in b.news]
    assert len(a.prices) == cfg.data.n_days
    assert a.meta["lag"] >= 1


def test_lexicon_label():
    from finsent.data import lexicon
    assert lexicon.lexicon_label("shares surge as profit beats estimates")[0] == "positive"
    assert lexicon.lexicon_label("shares plunge on a loss and downgrade")[0] == "negative"
    assert lexicon.lexicon_label("company reports the meeting schedule")[0] == "neutral"


def test_lexicon_classifier_accurate(cfg):
    from finsent.data.synth_news import make_dataset, to_label_examples
    from finsent.models.baseline import LexiconClassifier
    from finsent.training import metrics as M
    texts, gold = to_label_examples(make_dataset(cfg))
    preds = [p[0] for p in LexiconClassifier().predict(texts)]
    cm = M.classification_metrics(gold, preds)
    assert cm["accuracy"] > 0.8


# ---- aggregation + shift ----------------------------------------------------------------------

def test_aggregate_index(cfg):
    from finsent.aggregate.timeseries import aggregate, coverage
    arts = [{"date": "2023-01-02", "label": "positive"}, {"date": "2023-01-02", "label": "negative"},
            {"date": "2023-01-03", "label": "positive"}, {"date": "2023-01-03", "label": "positive"}]
    rows = aggregate(arts, window="D")
    assert len(rows) == 2 and rows[0]["index"] == 0.0 and rows[1]["index"] == 1.0
    assert coverage(rows, 2)["coverage"] == 1.0


# ---- correlation metrics ----------------------------------------------------------------------

def test_pearson_and_leadlag():
    from finsent.training.metrics import lead_lag, pearson
    x = [1, 2, 3, 4, 5, 6, 7, 8]
    y = [1.1, 2.0, 2.9, 4.2, 5.1, 5.9, 7.0, 8.1]
    r, p = pearson(x, y)
    assert r > 0.95 and p < 0.05
    # y leads/lags: shift to create a lead-lag peak
    s = [0, 1, 0, -1, 0, 1, 0, -1, 0, 1]
    rr = [0, 0, 1, 0, -1, 0, 1, 0, -1, 0]   # returns = sentiment shifted by +1 (sentiment leads)
    ll = lead_lag(s, rr, max_lag=3)
    assert ll["best_lag"] == 1


def test_ece_perfect_calibration():
    from finsent.training.metrics import expected_calibration_error
    assert expected_calibration_error([1.0, 1.0], [True, True]) == 0.0


# ---- agent (D1-D5) ----------------------------------------------------------------------------

def test_agent_all_five_decisions(cfg):
    from finsent.agent.sentiment_agent import SentimentAgent
    from finsent.data import samples
    agent = SentimentAgent(cfg, load_model=False)
    news, prices = samples.seed_news(cfg)
    job = agent.run(news, prices, save=False)
    assert [d.id for d in job.decisions] == ["D1", "D2", "D3", "D4", "D5"]


def test_agent_recovers_correlation(cfg):
    from finsent.agent.sentiment_agent import SentimentAgent
    from finsent.data import samples
    agent = SentimentAgent(cfg, load_model=False)
    news, prices = samples.seed_news(cfg)
    out = agent.analyze(news, prices)
    assert out["status"] == "completed"
    ll = out["correlation"]["lead_lag"]
    assert ll["best_lag"] >= 1 and abs(ll["best_r"]) >= 0.2   # recovers the baked-in lead-lag


def test_agent_control_no_correlation(cfg):
    from finsent.agent.sentiment_agent import SentimentAgent
    from finsent.data import samples
    agent = SentimentAgent(cfg, load_model=False)
    news, prices = samples.seed_news(cfg, beta_override=0.0)
    out = agent.analyze(news, prices)
    assert out["status"] == "no_correlation"
    assert not out["correlation"].get("contemporaneous", {}).get("significant", False)


def test_agent_too_few_articles_fails(cfg):
    from finsent.agent.sentiment_agent import SentimentAgent
    from finsent.agent.state import JobStatus
    agent = SentimentAgent(cfg, load_model=False)
    job = agent.run([{"date": "2023-01-02", "text": "TechCorp shares surge"}], None, save=False)
    assert job.status is JobStatus.FAILED


# ---- evaluate / report / grading --------------------------------------------------------------

def test_evaluate_offline_beats_majority(cfg):
    from finsent.training.evaluate import evaluate
    rep = evaluate(cfg, save=False, load_model=False, limit=300)
    assert rep["systems"]["model"]["macro_f1"] > rep["systems"]["majority"]["macro_f1"]
    assert rep["market_correlation_check"]["detects_real_corr"] is True
    assert rep["market_correlation_check"]["control_abstains"] is True


def test_train_baseline_and_quality(cfg):
    from finsent.training.train_baseline import train_baseline
    from finsent.analysis.quality import quality_report
    out = train_baseline(cfg, limit=400)
    assert out["test_macro_f1"] is not None
    q = quality_report(cfg, save=False)
    assert "model_accuracy" in q and "detects_real_corr" in q


def test_report_and_slides(cfg):
    from finsent.autoreport.report_pdf import generate_report
    from finsent.autoreport.slides_pptx import generate_slides
    rp = generate_report(cfg)
    sp = generate_slides(cfg)
    assert rp.endswith((".pdf", ".md"))
    assert sp.endswith((".pptx", ".md"))


def test_grading_runs():
    from pathlib import Path
    from finsent.grading.checklist import build_checklist
    repo = Path(__file__).resolve().parents[1]
    res = build_checklist(repo)
    assert res["summary"]["FAIL"] == 0, [i for i in res["items"] if i["status"] == "FAIL"]
