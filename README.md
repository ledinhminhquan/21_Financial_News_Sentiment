# Financial News Sentiment + Market Correlation (`finsent`)

> Classify the sentiment of **financial news** (positive / negative / neutral), **aggregate** it into
> a sentiment-index time series, detect **shifts**, and **correlate** it with a stock-index return
> series — **observationally**, with statistical-significance gating. A **FinBERT** classifier is the
> trainable core (vs TF-IDF + finance-lexicon baselines); a deterministic agent (D1–D5) **abstains** on
> low-confidence articles and reports a correlation **only when it is meaningful**.

NLP in Industry — Final Assignment, **Project 21** (custom). Author: **Le Dinh Minh Quan (23127460)**.
Extends the student proposal (FinBERT sentiment + TF-IDF baseline + dashboard) with an **agentic,
significance-gated market-correlation** layer.

> ⚠️ **NOT investment advice.** This is an OBSERVATIONAL, historical analysis. It is not a prediction
> or a trading signal, and a sentiment–return correlation **does not imply causation**.

---

## What it does

```
dated news ──▶ [FinBERT / TF-IDF / lexicon] ──▶ per-article sentiment (+ calibrated confidence)
            ──▶ D3 calibrated ABSTENTION (drop low-confidence articles)
            ──▶ D4 aggregate into a daily/weekly sentiment INDEX + z-score SHIFT detection
            ──▶ D5 MARKET CORRELATION (Pearson + lead-lag, SIGNIFICANCE-GATED) ──▶ report + dashboard
```

The only trained component is the **sentiment classifier**; the aggregation and correlation are
algorithmic. The whole pipeline runs **fully offline** on a synthetic generator: dated headlines carry
an **embedded gold label**, and a **price series is genuinely driven by the lagged sentiment** — so the
market-correlation signal is real and recoverable, and a **β=0 control** lets us verify the agent
reports *no correlation* when there is none.

## Quickstart (offline, no GPU)

```bash
pip install -e .                       # core deps (numpy, sklearn, pydantic, pyyaml, joblib)

finsent demo-agent --fast              # run the agent: 5 decisions + the recovered correlation
finsent analyze --fast                 # full agent output on a synthetic news batch
finsent analyze --fast --control       # β=0 control -> correctly reports "no_correlation"
finsent evaluate --fast                # Accuracy/Macro-F1/ECE vs baselines + the correlation check
finsent autopilot --no-train           # full pipeline -> report.pdf + slides.pptx + bundle
finsent grade                          # rubric self-check (target score 1.0)
```

Everything above runs with **no torch, no network**.

## Train on Colab / H100

Open [`notebooks/Financial_News_Sentiment_Colab_H100.ipynb`](notebooks/Financial_News_Sentiment_Colab_H100.ipynb),
set the GPU runtime, **Run all** → the **one-button autopilot** fine-tunes FinBERT on Financial
PhraseBank and writes `report.pdf` + `slides.pptx` + a bundle to your Drive. Walkthrough:
[`notebooks/COLAB_GUIDE.md`](notebooks/COLAB_GUIDE.md).

```bash
pip install -e ".[all]"                # torch + transformers + serving + report + market data
finsent train-classifier               # fine-tune FinBERT (fixed 0=neg/1=neu/2=pos head)
finsent evaluate                       # full eval with the fine-tuned model
finsent serve --ui                     # FastAPI at :8000 + Gradio dashboard at :8000/ui
```

## Model & data stack (verified on the HF Hub)

| Component | Default | License |
|-----------|---------|---------|
| **Classifier (trained)** | **`ProsusAI/finbert`** (FinBERT, fixed 0/1/2 head) | Apache upstream; **no HF-card license → FLAG** |
| Backbone fallback | `distilbert-base-uncased` | Apache-2.0 |
| Zero-shot reference | `mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis` | Apache-2.0 |
| Baselines | TF-IDF + LogReg · finance **lexicon** (LM-style) · majority · random | — |
| **Sentiment data** | `takala/financial_phrasebank` (`sentences_allagree`) | **CC-BY-NC-SA-3.0 — NON-COMMERCIAL → FLAG** |
| Market prices | yfinance / Stooq / FRED / vnstock (VN-Index) | provider terms; pull at runtime |

⚠️ **Label-order gotcha (load-bearing):** FinBERT's `id2label` is **positive-first**, finbert-tone is
neutral-first — predictions are mapped **by label name, never by index**. ⚠️ Financial PhraseBank is
**non-commercial**; market data is redistribution-restricted (pulled at runtime, never committed). The
**synthetic generator** is the license-clean offline default. Vietnamese is a flagged extension
(`vinai/phobert-base` MIT; PhoBERT v2 is AGPL). All flagged in [`docs/data_card.md`](docs/data_card.md)
and [`LICENSE`](LICENSE).

## Metrics

- **Classification:** Accuracy + **Macro-F1** (headline; imbalanced 3-class) + per-class P/R/F1 +
  weighted-F1 + confusion + **ECE** (calibration — overconfidence in finance is dangerous).
- **Correlation:** Pearson r + p-value + lead-lag best-lag.
- **Agent:** does it **recover** the baked-in sentiment→return lead-lag, and does the **β=0 control**
  correctly report *no correlation* (the false-positive guard)?
- **Baselines:** TF-IDF + LogReg, finance lexicon, majority (neutral), random.

Offline-verified: TF-IDF/lexicon model Accuracy/Macro-F1 ≈ **1.0** on the (separable) synthetic set vs
majority Macro-F1 ≈ **0.21**; the agent **recovers the ~2-day lead-lag (r ≈ 0.44, significant)** and the
**β=0 control reports `no_correlation`**; ECE ≈ 0.02; all 5 decisions fire.

## The agent — five decision points

| # | State | Decision (acts on) | Branches |
|---|-------|--------------------|----------|
| **D1** | ingest | ≥ `min_articles` valid dated articles | proceed / fail |
| **D2** | classify | per-article sentiment + confidence + margin | — |
| **D3** | abstain | drop articles below `abstain_min_conf` / `abstain_min_margin` | confident / many-abstained |
| **D4** | aggregate | daily/weekly index + coverage gate + z-score shift detection | ok / low-coverage |
| **D5** | correlate | Pearson + lead-lag, **report only if significant** | significant / not-significant |

An optional LLM **brain** (`anthropic`, **OFF by default**) only adds a neutral one-sentence gloss — it
never gives investment advice or changes any label/index/verdict; the default runs with **zero paid API calls**.

## Repository layout

```
src/finsent/
  config.py  cli.py  logging_utils.py
  data/          synth_news.py lexicon.py samples.py dataset.py download_dataset.py
  models/        baseline.py classifier.py sentiment.py model_registry.py
  aggregate/     timeseries.py shift_detect.py
  market/        prices.py correlate.py
  training/      train_classifier.py train_baseline.py evaluate.py tune.py metrics.py
  agent/         sentiment_agent.py tools.py policy.py state.py llm_orchestrator.py
  api/           main.py schemas.py dependencies.py ui.py app_combined.py
  analysis/      error_analysis.py latency.py quality.py
  autoreport/    artifact_loader.py charts.py report_pdf.py slides_pptx.py
  monitoring/    drift_report.py
  automation/    autopilot.py
  grading/       checklist.py
docs/   (14 Section-I docs + DESIGN_BRIEF)   notebooks/   tests/   configs/   app/   deploy/   sample_data/
```

## Documentation

All Section-I deliverables live in [`docs/`](docs/): problem definition, data description &
[data card](docs/data_card.md), [model selection](docs/model_selection.md),
[architecture](docs/architecture.md), [agent architecture](docs/agent_architecture.md),
[sentiment & correlation evaluation](docs/sentiment_evaluation.md), [deployment](docs/deployment.md),
[continual learning & monitoring](docs/continual_learning_monitoring.md),
[privacy & robustness](docs/privacy_robustness.md), [project plan](docs/project_plan.md),
[ethics statement](docs/ethics_statement.md), [model card](docs/model_card.md), and the slide outline.

## Tests

```bash
pip install -e . pytest && pytest -q     # offline; no torch / network
```

## Ethics

Observational only — **not investment advice**, a prediction, or a trading signal; a sentiment–return
correlation is descriptive and can be spurious or regime-dependent (**correlation ≠ causation**). The
classifier is **calibrated** (ECE) and the agent **abstains** on low-confidence articles and weak
correlations; every response carries the disclaimer. See [`docs/ethics_statement.md`](docs/ethics_statement.md).

## License

Code: [MIT](LICENSE). Third-party models/datasets/market-data retain their own licenses (Financial
PhraseBank is **non-commercial**; FinBERT's HF card has no license — see the data card). This MIT
license covers only the code in this repository.
