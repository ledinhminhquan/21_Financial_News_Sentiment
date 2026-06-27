# P21 — Financial News Sentiment + Market Correlation — Slide Deck Outline

**Author:** Le Dinh Minh Quan (23127460) · **Course:** NLP in Industry — Final Assignment (custom 21st project)
**Package:** `finsent` · **Folder:** `21_Financial_News_Sentiment`
**Deck length:** ~12 content slides + title. One slide per section below, each with 3–5 sub-bullets. Speaker notes are flagged with *Note:*.

> Framing reminder for the whole deck: this is an **observational, historical** analysis — **NOT investment advice, prediction, or a trading signal**. Keep that disclaimer visible on every market-related slide.

---

## Slide 1 — Title

- **Financial News Sentiment Analysis + Market Correlation** — classify financial-news sentiment, build a daily/weekly sentiment index, and observationally correlate it with stock-index returns.
- Le Dinh Minh Quan · Student 23127460 · NLP in Industry — Final Assignment (custom 21st project).
- One-line pitch: *"From per-article tone to a significance-gated sentiment-vs-market lens — with calibrated abstention, not advice."*
- Subtitle tags: English (Vietnamese as a flagged extension) · FinBERT + TF-IDF/lexicon baselines · 5-decision deterministic agent · dashboard.
- *Note:* state up front that the deliverable is a dashboard, and that the market lens is descriptive, not predictive.

---

## Slide 2 — Problem & Use Cases (observational)

- **Task:** given a batch of dated financial-news items, label each **positive / negative / neutral**, then aggregate into a **sentiment-index time series** and detect **sentiment shifts**.
- **Enhancement:** correlate the aggregated sentiment with a **stock-index return series** (the title references the Vietnamese market / VN-Index) as a **historical** observation — Pearson + lead-lag, significance-gated.
- **Use cases:** media-tone monitoring for analysts/journalists, regime/shift surveillance, post-hoc event review — all **descriptive**, never auto-recommendation.
- **Explicit non-goals:** no price forecast, no buy/sell signal, no trade execution; **correlation ≠ causation** is stated on every output.
- *Note:* this framing is the ethical centerpiece and is what makes the market-correlation enhancement defensible.

---

## Slide 3 — The classify → aggregate → correlate Pipeline

- **Stage 1 — Classify:** per-article sentiment + **calibrated confidence** from a FinBERT-family classifier (offline core = TF-IDF / finance lexicon).
- **Stage 2 — Aggregate:** map each label to a score (**negative = −1, neutral = 0, positive = +1**); the **sentiment index per window = mean score** over confident articles (daily / weekly), with shift detection.
- **Stage 3 — Correlate:** align the index to **stock-index returns** (not price levels), compute **Pearson r + p-value + lead-lag**, and **gate on significance** before reporting anything.
- **Only one trained component** — the classifier. Aggregation, shift detection, and correlation are deterministic algorithms, so the synthetic spine can isolate the classifier as the only measured part.
- *Note:* canonical label order **0 = negative, 1 = neutral, 2 = positive** is load-bearing throughout the codebase.

---

## Slide 4 — Data (PhraseBank NC + synthetic generator + market prices)

- **Canonical labelled corpus:** `takala/financial_phrasebank`, config `sentences_allagree` (high inter-annotator agreement; labels `{0:neg, 1:neu, 2:pos}`; neutral-heavy ~59%). ⚠️ **CC-BY-NC-SA-3.0 NON-COMMERCIAL** — usable for coursework with citation, not shippable commercially; derivatives inherit NC + ShareAlike.
- **Clean MIT alternatives (flagged caveats):** `zeroshot/twitter-financial-news-sentiment` (Bearish/Bullish ids **swapped** vs ours → remap), `TheFinAI/fiqa-sentiment-classification` (continuous score → binned), `Jean-Baptiste/financial_news_sentiment` (only real news-article text).
- **Primary offline data = synthetic generator** (`data/synth_news.py`): a smooth latent daily "market mood" drives each day's headline label distribution; headlines are built from a finance lexicon so the **gold label is embedded and recoverable**.
- **Market prices:** all real routes (Yahoo/yfinance, Stooq, FRED, vnstock for VN-Index) are ⚠️ **redistribution-restricted** — pulled at runtime, never committed; the **synthetic correlated price series is the offline default**.
- *Note:* no validated Vietnamese financial-sentiment dataset/model exists → Vietnamese is a flagged extension only.

---

## Slide 5 — Classifier + Baselines + the id2label Gotcha

- **Trainable core:** a fine-tuned **FinBERT-family** sentiment classifier — default `ProsusAI/finbert` (3-class), fine-tuned to a **fixed head 0=neg / 1=neu / 2=pos**. ⚠️ Apache-2.0 upstream on GitHub but **no license on its HF card** — flag and cite the GitHub LICENSE. Backbone fallback: `distilbert-base-uncased`.
- **⚠️ The id2label gotcha (load-bearing):** per-model native label order differs — `ProsusAI/finbert` is **positive-first**, `yiyanghkust/finbert-tone` is **neutral-first** — so **map predictions by LABEL NAME, never by index**, or every prediction is silently corrupted.
- **Cleanest-license zero-shot reference:** `mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis` (Apache-2.0, already canonical order).
- **Baselines (proposal requires the TF-IDF comparison):** TF-IDF + LinearSVC / LogReg (sklearn, also the offline core), **majority** (always neutral), a finance **lexicon** baseline (Loughran-McDonald style; full LM dict not on HF → compact in-repo lexicon), and **random**.
- *Note:* expected ordering — majority < lexicon ≈ TF-IDF+linear < zero-shot FinBERT < fine-tuned FinBERT.

---

## Slide 6 — Metrics (Accuracy / Macro-F1 + ECE + correlation recovery)

- **Classification:** **Accuracy + Macro-F1** (headline, for the imbalanced 3-class problem) + per-class P/R/F1 + weighted-F1 + confusion matrix.
- **Calibration:** **ECE** (+ reliability diagram) — overconfidence in finance is dangerous, so calibration is a first-class metric, paired with abstention.
- **Correlation:** **Pearson r + p-value** (numpy t-approximation, no scipy) and **lead-lag best-lag** over lags in `[−max_lag, +max_lag]`.
- **Agent-level metrics:** detects-the-real-correlation, **recovers the lead-lag**, and the **beta = 0 control correctly reports no_correlation** (the abstention test).
- *Note:* the synthetic spine bakes in a known lead-lag answer, so correlation code is unit-testable against ground truth.

---

## Slide 7 — The 5-Decision Agent (the value-add)

- Deterministic **FSM with 5 decision points** (`src/finsent/agent/`), the mandatory agentic component.
- **D1 ingest** (enough valid dated articles) → **D2 classify** (per-article sentiment + confidence) → **D3 calibrated abstention** (drop articles below `abstain_min_conf = 0.45` / margin < 0.10 from the index).
- **D4 aggregate + shift-detect** (daily/weekly index + coverage gate + **z-score shift detection**) → **D5 market-correlate + report** with a **significance GATE**: report a correlation only if `|r| ≥ min_abs_corr` and `p < alpha`, else **"no meaningful correlation"**.
- **Value-add over a plain classifier** = calibrated abstention + temporal aggregation + shift detection + the **significance-gated, observational market-correlation lens**.
- Optional **LLM brain (anthropic) OFF by default** — advisory one-sentence gloss only; **never** gives investment advice or changes the labels / index / verdict.

---

## Slide 8 — Results

- **Classification (offline lexicon classifier + synthetic data):** Accuracy **~0.93**, Macro-F1 **~0.93**.
- **Correlation recovery:** the agent **recovers the baked-in lead-lag** — sentiment **leads returns ~2 days, r ~0.44** — on the synthetic correlated price series.
- **Control:** the **beta = 0 control reports no_correlation** — no hallucinated signal, demonstrating the significance gate works.
- **Coverage:** **all 5 decision points fire** end-to-end on the offline path (no torch, no network).
- *Note:* these are verified offline numbers on the synthetic spine; fine-tuned FinBERT on real PhraseBank is the upper track for the report.

---

## Slide 9 — The Dashboard

- **Gradio dashboard** = the final product: an interactive view over `/analyze` results.
- **Sentiment timeline** — the daily/weekly sentiment index over time, with detected **shift markers**.
- **Pos / neg / neu ratios** — class distribution per window (surfacing the neutral-heavy imbalance).
- **Sentiment-vs-market overlay** — the sentiment index plotted against stock-index returns, annotated with the **significance-gated** correlation + best lag (or "no reliable signal").
- **Persistent disclaimer:** observational only, not investment advice, correlation ≠ causation.

---

## Slide 10 — Deployment

- **FastAPI** — `POST /analyze`: a batch of dated news (+ optional prices) → per-article sentiment + the sentiment-index time series + shifts + the significance-gated correlation + a disclaimer.
- **Gradio dashboard** — sentiment timeline, pos/neg/neu ratios, sentiment-vs-market overlay.
- **Packaging:** Docker + Hugging Face Space.
- **Offline by default:** TF-IDF / lexicon classifier + synthetic prices, runs on **CPU** with no torch and no network.
- *Note:* real price routes are flag-gated and pulled at runtime — nothing redistribution-restricted is committed.

---

## Slide 11 — Ethics (the centerpiece)

- **Observational only** — explicitly **NOT investment advice / prediction / a trading signal**; no auto-recommendation, no auto-action.
- **Correlation ≠ causation** — stated prominently; lead-lag / temporal results acknowledge reverse causality (news-follows-price) and confounders (macro events drive both).
- **Calibration + abstention** — low confidence is never presented as certainty; the agent abstains on low-confidence articles and on weak/insignificant correlations.
- **Significance gating + robustness** — guards against spurious correlation on short windows; class imbalance, label subjectivity / agreement levels in PhraseBank, and distribution shift over time are disclosed.
- **Licensing honesty** — ⚠️ PhraseBank is **NC**; market data is **redistribution-restricted**; both respected (cited, runtime-pulled, never committed). The **LLM brain is off** by default.

---

## Slide 12 — Conclusion + Future Work

- **Conclusion:** a calibrated, abstaining financial-sentiment pipeline that goes beyond a plain classifier — temporal aggregation + shift detection + a **significance-gated, observational** market-correlation lens.
- **Verified:** acc ~0.93 / Macro-F1 ~0.93 offline; recovers the ~2-day lead-lag (r ~0.44); the beta = 0 control abstains; all 5 agent decisions fire.
- **Future work — data:** real dated **news streams** (Jean-Baptiste / financial-news-article corpora) and real index returns pulled at runtime under their licenses.
- **Future work — language & method:** the flagged **Vietnamese** extension (base `vinai/phobert-base` MIT; ⚠️ phobert-v2 is AGPL-3.0), proper **event studies** around shift dates, and richer correlation (Spearman, rolling-window, Granger as descriptive notes).
- **Reuse credit:** built on P11 (calibration/ECE + abstention), P12 (drift → shift detection), P18 (temporal reasoning), and the P02/P11 templates + embedded-gold synthetic spine pattern.
