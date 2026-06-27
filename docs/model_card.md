# Model Card — P21 Financial-News Sentiment Classifier (`finsent`)

**Model name:** `finsent-finbert` — fine-tuned FinBERT-family financial-news sentiment classifier
**Project:** P21 — *Financial News Sentiment Analysis + Market Correlation*
**Package / folder:** `finsent` · `21_Financial_News_Sentiment`
**Author:** Le Dinh Minh Quan (student 23127460)
**Course:** NLP in Industry — Final Assignment (21st / custom project)
**Date:** 2026-06-27
**Card version:** 1.0
**Status:** Stack + design LOCKED (see `docs/DESIGN_BRIEF.md`, the single source of truth).

> **READ THIS FIRST — what this model is and is not.**
> This model classifies the **sentiment of financial news** into **negative / neutral / positive** so that per-article sentiment can be **aggregated into an observational sentiment-index time series** and, as a downstream historical lens, **correlated with stock-index returns**.
> It is **NOT** an investment-advice, trading-signal, price-forecasting, or recommendation model. The market-correlation layer that consumes its outputs is **observational only**, and **correlation is not causation**. See *Ethical Considerations* and *Out-of-Scope / Prohibited Uses*.

---

## 1. Model Overview

| Field | Value |
|---|---|
| **Task** | Single-text, 3-class sentiment classification of financial news (headlines / short articles) |
| **Classes (canonical, load-bearing)** | `0 = negative` · `1 = neutral` · `2 = positive` |
| **Per-article numeric score** | `negative = −1` · `neutral = 0` · `positive = +1` (mean over a window = the sentiment index) |
| **Base model (DEFAULT)** | `ProsusAI/finbert` (BERT-base, ~110M params, max sequence length 512) |
| **Architecture** | `BertForSequenceClassification` with a **fixed 3-way head `{0:neg, 1:neu, 2:pos}`** |
| **Fine-tuning data (primary)** | `takala/financial_phrasebank`, config `sentences_allagree` — **⚠️ CC-BY-NC-SA-3.0 NON-COMMERCIAL** |
| **Offline default data** | Synthetic embedded-gold news generator (`src/finsent/data/synth_news.py`) + finance lexicon |
| **Primary metrics** | Accuracy + **Macro-F1** (headline; neutral-heavy imbalance) + per-class P/R/F1 + weighted-F1 + confusion matrix + **ECE** (calibration) |
| **Language** | English (verified default); Vietnamese is a **flagged, unvalidated extension** |
| **Backbone fallback** | `distilbert-base-uncased` (fresh head) |
| **Intended deployment** | FastAPI `POST /analyze` + Gradio dashboard + Docker / HF Space; CPU-capable in offline mode |

---

## 2. Intended Use

### Primary intended use
- Assign a **negative / neutral / positive** sentiment label (with a calibrated confidence) to a single English financial-news item (headline or short article).
- Feed those per-article labels and scores into the P21 pipeline that builds a **daily/weekly sentiment-index time series** (`mean(score)` per window), detects **sentiment shifts**, and runs an **observational, significance-gated correlation** of that index against a stock-index **return** series.
- Serve as the **trainable core** of P21 — the *only* learned component. Aggregation, shift detection, and market correlation are deterministic algorithms layered on top of this model's outputs.

### Intended users
- The course grader / reviewer evaluating P21.
- Researchers and students studying financial-news sentiment as an **observational** signal, in an academic / non-commercial setting.

### Intended context
- Batch analysis of **dated** news for retrospective, descriptive study of how aggregated news sentiment moves relative to market returns.
- Offline-first: the verified default path uses the synthetic spine + a finance-lexicon / TF-IDF baseline and requires **no torch and no network**; the fine-tuned FinBERT core is the upgrade path when the model and (NC) data are available.

---

## 3. Out-of-Scope / Prohibited Uses

This model **must not** be used for:

- **Investment advice, trading signals, or buy/sell/hold recommendations.** The system emits no auto-action and makes no forecast. The downstream correlation is historical/descriptive only.
- **Price or return prediction.** The model classifies *sentiment of text*; it is not trained or calibrated to predict market movements. The synthetic `return_t = β·sentiment_{t−1} + ε_t` link exists **only** to make the correlation code testable against a known answer — it is not a claim about real markets.
- **Causal claims.** Any lead-lag, Granger, or event-study result downstream is a *statistical temporal* observation, never structural causation (reverse causality "news follows price" and common-cause macro confounders are explicitly acknowledged).
- **High-stakes automated decisions** of any kind (real-money allocation, automated execution, risk limits). The model is **not calibrated for trading**, and overconfidence in finance is dangerous.
- **General-domain sentiment** outside finance, **non-English** text in production (Vietnamese is unvalidated), or **commercial redistribution** of any artifact derived from the NC training data.

---

## 4. Base Model, Label Order, and the `id2label`-by-name Gotcha

### Base model and licensing ⚠️
The locked default base is **`ProsusAI/finbert`** (BERT-base, ~110M, the de-facto FinBERT standard, originally trained on Financial PhraseBank — giving the cleanest "FinBERT-family fine-tune" story).

> **⚠️ LICENSE FLAG (base model).** `ProsusAI/finbert` has **no license on its Hugging Face model card**. Its source repository (`ProsusAI/finBERT` on GitHub) carries an **Apache-2.0 LICENSE**, so the upstream code is Apache-2.0, but **this status lives in GitHub, not the HF card** — cite the GitHub LICENSE in documentation; do not assume the HF card grants anything. Treat the HF card license as **unclear** and flag it.

License flags for related references used in P21:
- `yiyanghkust/finbert-pretrain`, `yiyanghkust/finbert-tone` — **no license on HF ⚠️** (Apache-2.0 upstream).
- `ahmedrachid/FinancialBERT-Sentiment-Analysis` — **unlicensed anywhere ⚠️⚠️** — do not depend on it.
- `kk08/CryptoBERT` — unlicensed ⚠️, binary (no neutral) — excluded from the 3-class harness.
- **Cleanest license** zero-shot reference: `mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis` — **Apache-2.0 ✅**, DistilRoBERTa (~82M), and conveniently already in canonical `{0:neg, 1:neu, 2:pos}` order.
- Backbone fallback `distilbert-base-uncased` — Apache-2.0 ✅.

### Canonical label order (load-bearing)
The fine-tuned head is **fixed** to the canonical internal order:

```
0 = negative   1 = neutral   2 = positive
```

All references and baselines are remapped to this order. The per-article numeric score used for aggregation is `negative = −1`, `neutral = 0`, `positive = +1`; the sentiment index over a window is the **mean** of those scores.

### ⚠️ The `id2label`-by-name gotcha (load-bearing)
Different FinBERT-family models use **different native label orders**. A wrong index remap silently corrupts *every* prediction (and therefore the whole sentiment index and every correlation). **Always map predictions by LABEL NAME, never by index.**

| Model | Native `id2label` | Action |
|---|---|---|
| `ProsusAI/finbert` | `{0:positive, 1:negative, 2:neutral}` — **positive-first ⚠️** | remap by name → `{neg:0, neu:1, pos:2}` |
| `yiyanghkust/finbert-tone` | `{0:Neutral, 1:Positive, 2:Negative}` — **neutral-first ⚠️** | remap by name |
| `mrm8488/distilroberta-…` | `{0:neg, 1:neu, 2:pos}` ✅ | already canonical |
| `ahmedrachid/FinancialBERT-…` | `{0:neg, 1:neu, 2:pos}` ✅ | already canonical (but unlicensed) |
| `zeroshot/twitter-financial-news-sentiment` (data) | `{0:Bearish, 1:Bullish, 2:Neutral}` | **0/1 swapped** vs ours — remap `Bearish→neg, Bullish→pos, Neutral→neu` |

> **Rule of thumb baked into the registry:** read each model's `config.json` `id2label`, then build a name→canonical-id mapping. Never assume index 2 is "positive."

---

## 5. Training Data

### Primary labelled corpus — `takala/financial_phrasebank` ⚠️ NON-COMMERCIAL
- **Source:** Malo et al. 2014 (arXiv:1307.5336). 4,840 expert-annotated financial sentences; `train` split only (you create your own train/val/test split).
- **Headline config:** `sentences_allagree` (2,264 sentences, 100% annotator agreement — clean benchmark). Also report `sentences_75agree` (3,453) for literature comparability. Scores on `allagree` (~0.97–0.98 acc) and `50agree` (~0.85–0.88 acc) are **not comparable** — always state which config.
- **Label distribution:** `{0:neg, 1:neu, 2:pos}`, **~59% neutral** (neutral-heavy imbalance — the reason Macro-F1 is the headline metric).
- **⚠️ LICENSE FLAG:** **CC-BY-NC-SA-3.0 — NON-COMMERCIAL.** Usable to train and report on for coursework **with citation**, but **not shippable in a commercial product**; any redistributed derivative inherits **NC + ShareAlike**. The fine-tuned weights are an NC-derived artifact — academic use only.
- **Caveat:** loads via `load_dataset("takala/financial_phrasebank", "sentences_allagree", trust_remote_code=True)`; the HF dataset Viewer 500s on this repo (custom loader, no parquet) — schema confirmed from the card + paper.

### Offline default — synthetic embedded-gold corpus (no torch / no network)
The locked CI/test default (`use_hf=False`) is a **synthetic generator** (`src/finsent/data/synth_news.py`): a smooth latent daily "market mood" drives each day's headline sentiment-label distribution (neutral-heavy, PhraseBank-like). Headlines are built from a finance lexicon (`lexicon.py`) carrying **implicit** finance sentiment ("missed estimates", "guidance cut", "beats", "headwinds") so the gold label is **embedded and recoverable** and a lexicon/stub classifier is non-trivial. Defaults: `n_news=1200` across `n_days=180` trading days, `seed=42`.

### Other datasets (all flagged) used for cross-domain eval / robustness
- `zeroshot/twitter-financial-news-sentiment` — **MIT ✅**, but Bearish/Bullish ids are **swapped** vs ours (remap); tweets, not formal news.
- `TheFinAI/fiqa-sentiment-classification` — **MIT ✅**, continuous score → binned to 3 classes.
- `Jean-Baptiste/financial_news_sentiment` — **MIT ✅**, the only real *news-article* text (good for the agent's ingest).
- NC-by-inheritance derivatives (`FinanceInc/auditor_sentiment`, `nickmuchi/financial-classification`, `maguid28/…`, `flwrlabs/fingpt-sentiment-train`) — **flagged**: bundling PhraseBank carries NC over regardless of the stated tag.

### Vietnamese — flagged extension only ⚠️
**No validated Vietnamese financial-sentiment model or benchmark dataset exists on the Hub.** The VN path would fine-tune a general PhoBERT backbone (`vinai/phobert-base` — **MIT ✅**; `vinai/phobert-base-v2` — **AGPL-3.0 ⚠️**, copyleft/network clause) on a single unvalidated, unlicensed community set (`duong2110/finance-sentiment-vietnamese` — no card, **no license ⚠️**, label legend unverified). **English is the verified default; Vietnamese is an explicitly flagged, unvalidated extension.**

---

## 6. Training Procedure

- **Objective:** 3-class cross-entropy with a **fixed head** `{0:neg, 1:neu, 2:pos}`, so every zero-shot reference remaps to one order.
- **Class imbalance:** handled via Macro-F1 selection and class weights (not accuracy) given ~59% neutral.
- **Calibration:** ECE is measured; **temperature scaling** is the standard post-hoc fix (Guo et al. 2017, arXiv:1706.04599). Overconfidence in finance is treated as a first-class risk, not an afterthought.
- **Reproducibility:** seeded (`seed=42`); the offline synthetic spine makes the classifier the *only* "real" measured component, so its metrics are isolated from aggregation/correlation logic.
- **Baselines trained/run alongside** (proposal-required classical comparison): TF-IDF + `LinearSVC` and TF-IDF + `LogisticRegression` (LogReg for near-calibrated probabilities), a **majority-class** floor (always "neutral"), a **Loughran-McDonald-style finance lexicon** (⚠️ the full LM dictionary is **not on HF** — Notre Dame SRAF, free academic use with attribution; a compact in-repo lexicon is used), and a random baseline. Expected ordering: `majority < general lexicon < LM lexicon ≈ TF-IDF+SVM < zero-shot FinBERT < fine-tuned FinBERT`.

---

## 7. Evaluation & Metrics

### Classification metrics (3-class, neutral-heavy)
- **Headline: Macro-F1** (primary, because neutral dominates and accuracy alone misleads) **+ Accuracy.**
- **Per-class P/R/F1** for neg / neu / pos (negatives are rare and the most decision-relevant), **weighted-F1** (secondary), and a **confusion matrix** (neu↔pos and neu↔neg are the diagnostic story).
- **Calibration: ECE** + reliability diagram (optional MCE / Brier), with **temperature scaling** as the fix.
- **Abstention metrics:** risk-coverage curve, accuracy-on-accepted, abstention rate at the chosen threshold — the agentic value-add.

### Downstream correlation metrics (consume this model's index, not the classifier itself)
- Pearson **r** + p-value (numpy t-approximation, no scipy) vs **returns** (never price levels), with **n**.
- Lead-lag cross-correlation over lags `k ∈ [−5, +5]`; report the peak-`|r|` lag (does sentiment lead returns?).
- **Significance gating:** report a correlation **only if** `|r| ≥ min_abs_corr (0.2)` and `p < significance_alpha (0.05)` and enough aligned points; otherwise "no meaningful / no reliable correlation."

### Verified offline behavior (lexicon classifier + synthetic spine)
- **Accuracy ≈ 0.93**, **Macro-F1 ≈ 0.93** on the synthetic embedded-gold corpus.
- The agent **recovers the baked-in lead-lag**: sentiment leads returns by ≈ 2 days, `r ≈ 0.44`.
- The **`β = 0` control** correctly reports **no_correlation** (no hallucinated signal).
- All **5 agent decisions** fire correctly.

> These numbers are from the **deterministic lexicon/stub path on synthetic data**, used to validate the *pipeline*. The fine-tuned FinBERT core on real PhraseBank targets roughly **Macro-F1 ~0.80–0.86** on the harder agreement configs and **~0.97 acc** on `sentences_allagree` — never compare across configs.

---

## 8. Role in the Agent (calibrated abstention)

This model is invoked at decision points **D2/D3** of the deterministic 5-decision FSM agent (`src/finsent/agent/`):

| # | Decision | Uses | Threshold | On fail |
|---|---|---|---|---|
| D1 | Ingest gate | batch size + text validity | `min_articles=5`, `min_chars=10` | refuse: "insufficient input" |
| **D2/D3** | **Classify + calibrated abstention** | **this model's top-prob + (top1−top2) margin** | `abstain_min_conf=0.45`, `abstain_min_margin=0.10` | mark "uncertain", **exclude from the index** |
| D4 | Aggregate + shift gate | window coverage + z-score | `min_index_coverage=0.4`, `min_articles_per_window=3`, `shift_zscore=1.5` | "low-coverage index" / no shifts |
| D5 | Market-correlate + report gate | `|r|`, p-value, n | `require_significant_corr=True`, `min_abs_corr=0.2`, `significance_alpha=0.05`, `max_lag=5` | **ABSTAIN: "no reliable correlation"** |

**Calibrated abstention is core:** low-confidence articles (top-prob `< 0.45` or margin `< 0.10`) are dropped from the sentiment index rather than presented as certain. An optional LLM "brain" (`anthropic`, OFF by default) may add a one-sentence advisory gloss but **never** changes the labels, the index, or the verdict, and **never** gives investment advice.

---

## 9. Limitations

- **Domain & temporal (distribution) shift.** Trained on Financial PhraseBank (formal financial sentences, investor perspective). Performance degrades on tweets, casual text, novel jargon, and **future** news whose vocabulary/regime differs from training (financial language drifts over time).
- **Label subjectivity.** PhraseBank labels are an investor-perspective annotation; agreement configs materially change difficulty and scores. Sentiment of financial text is genuinely subjective at the margin (neu↔pos / neu↔neg).
- **Neutral-heavy imbalance (~59% neutral).** A naive model can look "accurate" while failing on the rare, decision-relevant negatives — hence Macro-F1 + per-class reporting.
- **English-centric.** Vietnamese is unvalidated (no benchmark, no licensed model/data); do not deploy non-English without separate validation.
- **NOT calibrated for trading.** Confidence scores are calibrated (ECE + temperature scaling) for *sentiment-classification* reliability and abstention — **not** for sizing positions, estimating returns, or any financial decision.
- **Implicit sentiment & negation.** Finance sentiment is often implicit ("missed estimates", "guidance cut"); the model can misread sarcasm, hedging, conditionals, and complex negation.
- **Single-text scope.** The model judges one item at a time; cross-article context, document structure, and source credibility are out of scope (handled, if at all, downstream).
- **Synthetic-eval ceiling.** The ~0.93 offline numbers validate the *pipeline*, not real-world FinBERT performance; real-data results will be lower and config-dependent.
- **Downstream correlation fragility.** Short windows, multiple-lag multiple comparisons (Bonferroni risk), regime breaks, and spurious correlation are real — mitigated by significance gating, but the gate can still pass on a confounded relationship. **Correlation ≠ causation.**
- **License-constrained.** The primary training corpus is **NC**; the fine-tuned weights and any derivative are **academic / non-commercial only**.

---

## 10. Ethical Considerations

- **Observational only — NOT investment advice.** This is the centerpiece. The model and its downstream sentiment-vs-market lens are **historical / descriptive**; no recommendation, forecast, trade signal, or auto-action is produced. Every report and the dashboard carry an explicit disclaimer.
- **Correlation is not causation** (stated prominently). Lead-lag / Granger / event-study outputs are statistical temporal observations; reverse causality (news follows price) and common-cause confounders (macro events drive both) are acknowledged.
- **Calibration against overconfidence.** Overconfidence in finance is dangerous → ECE + temperature scaling + **calibrated abstention** ensure low-confidence predictions are never presented as certain and are excluded from the index.
- **Significance gating against spurious signals.** The agent reports "no reliable signal" (rather than a misleading number) when correlation is weak, insignificant, or sample-starved; multiple-comparison and small-sample fragility are disclosed.
- **Label subjectivity & imbalance handled honestly** — report the agreement config, use Macro-F1 + class weights, never headline accuracy alone.
- **Licensing honesty.** Financial PhraseBank (and NC-derived datasets) are **CC-BY-NC-SA-3.0 — non-commercial**: cited, academic-use-only, flagged in the repo. Real market-price routes (Yahoo/yfinance, Stooq, FRED-S&P, vnstock for VN-Index) are **redistribution-restricted** → pulled at runtime, **never committed**; only derived correlation outputs/plots are stored. The synthetic price series is the offline default.
- **No auto-recommendation; LLM brain off by default.** The optional LLM gloss is advisory and neutral, never altering labels, the index, or the verdict.
- **Leakage discipline.** Each news item is aligned to the *next* tradable return; only past data feeds any rolling statistic.

---

## 11. How to Cite / Attribution

- **Base model:** Araci, D. (2019). *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models.* `ProsusAI/finbert` (Apache-2.0 per the GitHub `ProsusAI/finBERT` LICENSE; **no license on the HF card — flag**).
- **Training data:** Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). *Good debt or bad debt: Detecting semantic orientations in economic texts.* (arXiv:1307.5336). Dataset `takala/financial_phrasebank` — **CC-BY-NC-SA-3.0, NON-COMMERCIAL**.
- **Lexicon baseline:** Loughran, T. & McDonald, B. — Notre Dame SRAF financial sentiment word lists (sraf.nd.edu; free academic use, attribution required; full list not on HF — compact in-repo lexicon used).
- **Calibration:** Guo, C., et al. (2017). *On Calibration of Modern Neural Networks.* (arXiv:1706.04599).

---

## 12. Summary

`finsent-finbert` is a fine-tuned, FinBERT-family, 3-class financial-news sentiment classifier with a **fixed `0=neg/1=neu/2=pos` head**, designed as the single trainable core of an **observational** sentiment-aggregation + significance-gated market-correlation pipeline. It is reported with Accuracy + **Macro-F1** + per-class P/R/F1 + **ECE**, runs offline on a synthetic embedded-gold spine (verified acc/Macro-F1 ≈ 0.93; agent recovers the baked-in ~2-day lead-lag at `r ≈ 0.44` and abstains on the `β = 0` control), and is governed by **calibrated abstention** and an explicit ethics posture: **it is not investment advice, correlation is not causation, and the primary data is non-commercial.** Always map labels **by name** (`ProsusAI/finbert` is positive-first), never by index.
