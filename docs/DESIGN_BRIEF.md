# P21 — Financial News Sentiment Analysis + Market Correlation — DESIGN BRIEF (LOCKED)

**Author:** Le Dinh Minh Quan (23127460) · **Course:** NLP in Industry — Final Assignment (21st / custom project)
**Status:** Stack + design **LOCKED**. This document is the single source of truth; it supersedes the four finder reports it synthesizes.
**Canonical label order (load-bearing, matches `config.py`):** `0 = negative · 1 = neutral · 2 = positive`. Per-article numeric score: `negative = −1 · neutral = 0 · positive = +1`.

> **READ FIRST — license posture.** This is an academic deliverable. The *canonical* dataset (Financial PhraseBank) and several derivatives are **CC-BY-NC-SA-3.0 (NON-COMMERCIAL)** — usable to train and report on for coursework **with citation**, but NOT shippable in a commercial product and any redistributed derivative inherits NC + ShareAlike. Every real market-price route is **redistribution-restricted** (Yahoo / Stooq / FRED-S&P / vnstock). Therefore the **offline synthetic spine is the default**, and every NC / unclear-license asset is flagged inline below with ⚠️.

---

## 1. Problem statement + architecture

**Problem.** Given a batch of dated English (optionally Vietnamese) **financial news** items, classify each into **positive / negative / neutral**; **aggregate** the per-item sentiment into a daily/weekly **sentiment-index time series** and detect **sentiment shifts**; then — the agreed enhancement — **correlate** the aggregated sentiment with a **stock-index return series** as an **observational / historical** analysis (Pearson + Spearman + lead-lag), **with statistical-significance gating**. Final product = a **dashboard** (sentiment timeline, pos/neg/neu ratios, sentiment-vs-market overlay). This is **explicitly NOT investment prediction or advice** (see §10).

**Architecture (mirrors the other 20 projects).**

```
                 ┌─────────────────────────── OFFLINE SYNTHETIC SPINE (no torch / no network) ───────────────────────────┐
                 │  synth_news.py: templated finance headlines + embedded GOLD label   synth price: r_t = β·sent_{t−1}+ε  │
                 └───────────────────────────────────────────────┬──────────────────────────────────────────────────────┘
                                                                  │
 dated news ──▶  [TRAINABLE CORE]  ─────────────────────────────▶ per-article sentiment (+ calibrated confidence)
 (batch)         FinBERT-family classifier (fine-tuned)            │
                 vs. TF-IDF + LinearSVC / LogReg BASELINE          │  D2/D3: calibrated ABSTENTION on low-confidence
                 vs. Loughran-McDonald lexicon baseline            ▼
                                                          temporal AGGREGATION  ──▶ daily/weekly sentiment index
                                                                  │                 + SHIFT / regime detection (D4)
                                                                  ▼
                                                      MARKET CORRELATION (observational)  ──▶ Pearson/Spearman + lead-lag
                                                                  │                          + significance gating (D5)
                                                                  ▼
                                                            DASHBOARD + report  (ABSTAIN on weak / insignificant signal)
```

**What is trained = exactly one thing:** the financial-sentiment **classifier**. Aggregation, shift detection, and correlation are deterministic algorithms (not learned), which is *why* the synthetic spine can isolate the classifier as the only measured component. Module map (already scaffolded under `src/finsent/`): `data/` (synthetic generator + lexicon), `models/` (registry + classifier), `training/`, `aggregate/`, `market/`, `analysis/`, `agent/`, `monitoring/`, `api/`, `autoreport/`, `grading/`.

---

## 2. VERIFIED model stack (exact HF ids + licenses + label order)

> **Label order is load-bearing.** Each model's `id2label` was read from its actual `config.json`; they differ, and a wrong remap silently corrupts every prediction. **Canonical internal order = `{0:neg, 1:neu, 2:pos}`** — remap every model to this.

### Trainable core (the measured system) — DEFAULT
| Role | HF id | Arch / size | `id2label` (native) | License | Lock |
|---|---|---|---|---|---|
| **Core fine-tune base + zero-shot ref** | **`ProsusAI/finbert`** | BERT-base, ~110M, max 512 | `{0:positive, 1:negative, 2:neutral}` ⚠️ **positive-first — REMAP** | **None on HF card ⚠️; Apache-2.0 upstream** (`ProsusAI/finBERT` GitHub LICENSE) | **LOCKED as `model.base_model`** (matches `config.py`) |
| Optional in-domain backbone | `yiyanghkust/finbert-pretrain` | BertForMaskedLM, finance-pretrained (4.9B tok), vocab 30873 | (no head) | None on HF ⚠; Apache-2.0 upstream | Alt backbone if training a fresh head |
| Optional modern backbone | `answerdotai/ModernBERT-base` | 149.7M, 8192 ctx | (no head) | **apache-2.0 ✅** | Long-article option |

**Decision:** keep **`ProsusAI/finbert`** as the locked core (canonical, de-facto standard, 100M+ downloads, trained on Financial PhraseBank — gives the cleanest "FinBERT-family fine-tune" story). Fine-tune on Financial PhraseBank with a **fixed head `{0:neg,1:neu,2:pos}`** so all zero-shot references remap to one order. The Apache-2.0 status is real but lives in the **GitHub** LICENSE — cite that in docs, not the (silent) HF card.

### Zero-shot reference models (no training; for comparison + offline↔real bridge)
| HF id | Arch / size | `id2label` (native) | License | Note |
|---|---|---|---|---|
| **`mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis`** | DistilRoBERTa, **82.1M** | `{0:neg, 1:neu, 2:pos}` ✅ already canonical | **apache-2.0 ✅ (cleanest)** | Smallest/fastest; license-clean fallback |
| `yiyanghkust/finbert-tone` | BERT-base, vocab 30873 | `{0:Neutral, 1:Positive, 2:Negative}` ⚠️ **REMAP** | None on HF ⚠; Apache-2.0 upstream | Analyst-report "tone" reference |
| `ahmedrachid/FinancialBERT-Sentiment-Analysis` | BERT-base | `{0:neg, 1:neu, 2:pos}` ✅ | **None anywhere ⚠️⚠️** | Usable but **unlicensed — do not depend on** |
| `kk08/CryptoBERT` | BERT (binary) | `{LABEL_0:neg, LABEL_1:pos}` — **no neutral** | None ⚠️⚠️ | Crypto-only; **not** for general news |

**Canonical id2label remaps (paste into the model registry):**
- `ProsusAI/finbert`: `{0:pos, 1:neg, 2:neu}` → remap to `{neg:0, neu:1, pos:2}`
- `yiyanghkust/finbert-tone`: `{0:Neutral, 1:Positive, 2:Negative}` → remap
- `mrm8488/distilroberta-…` & `ahmedrachid/…`: `{0:neg, 1:neu, 2:pos}` (already canonical)
- `kk08/CryptoBERT`: binary `{0:neg, 1:pos}` (no neutral) — exclude from the 3-class harness

**Baseline (proposal explicitly requires a classical comparison):** **TF-IDF + `LinearSVC`** and **TF-IDF + `LogisticRegression`** (scikit-learn, no HF id, fully offline). LogReg gives near-calibrated probabilities for the ECE comparison; SVM is usually stronger. Plus a **majority-class** floor and a **Loughran-McDonald lexicon** baseline (see §6).

### Vietnamese — FLAGGED EXTENSION (English is the verified default)
No validated VN **financial**-sentiment **model** exists on the Hub. The only hit, `Boon0710/phoBert-based-financial-news-sentiment-classification`, is an **empty auto-card, `feature-extraction` pipeline, no id2label, no license, 0 likes — unusable**. The VN path = fine-tune a general PhoBERT backbone yourself:
- `vinai/phobert-base` — **MIT ✅** (the clean, standard VN backbone to fine-tune).
- `vinai/phobert-base-v2` — **AGPL-3.0 ⚠️** (copyleft/network clause; academic-OK, product-hostile).
- `wonrax/phobert-base-vietnamese-sentiment` — **MIT ✅**, but **general** (not finance) sentiment — stopgap reference only.
**Verdict:** English is the verified, measured default; Vietnamese is an explicitly flagged extension. State in docs that no validated VN *financial* sentiment model was found.

---

## 3. VERIFIED dataset stack (exact HF ids + licenses + schemas)

### Trainable-classifier data — DEFAULT
| HF id | Rows / splits | Schema | Labels | License | Lock |
|---|---|---|---|---|---|
| **`takala/financial_phrasebank`** (Malo et al. 2014, arXiv:1307.5336) | 4,840; **`train` only** (you split) | `sentence`(str), `label`(ClassLabel) | `{0:neg,1:neu,2:pos}`, **~59% neutral** | **CC-BY-NC-SA-3.0 — NON-COMMERCIAL ⚠️ FLAG LOUDLY** | **LOCKED** primary (matches `config.py`) |

- **Configs (must report which one):** `sentences_allagree` (2,264, 100% agreement, clean benchmark) · `sentences_75agree` (3,453) · `sentences_66agree` (4,217) · `sentences_50agree` (4,846, max data). FinBERT scores ~0.97–0.98 acc on `allagree` vs ~0.85–0.88 on `50agree` — **not comparable**. **Headline on `sentences_allagree`** (already the locked `data.sentiment_config`); also report `75agree` for literature comparability.
- **Caveats:** loads via `load_dataset("takala/financial_phrasebank", "sentences_allagree", trust_remote_code=True)`; HF Dataset **Viewer 500s** on this repo (custom loader, no parquet) — schema/labels above are from the card + paper, confirmed live, not the broken viewer.

### Permissive cross-domain eval / robustness slices (MIT — clean)
| HF id | Rows | Schema | Labels | License | Use |
|---|---|---|---|---|---|
| `zeroshot/twitter-financial-news-sentiment` | 11,932 (9.5k tr / 2.4k val; **no test**) | `text`, `label` | **`{0:Bearish,1:Bullish,2:Neutral}` ⚠️ remap** (0↔neg, 1↔pos, 2↔neu — **0/1 swapped** vs PhraseBank) | **MIT ✅** | Commercial-clean primary alt / domain-shift test; tweets not formal news |
| `TheFinAI/fiqa-sentiment-classification` (FiQA T1) | 1,173 (822/117/234) | `_id,sentence,target,aspect,score(float −1..1),type` | **continuous score — bin** (`<−0.1`→neg, `>0.1`→pos, else neu) | **MIT ✅** | Aspect-based extra eval slice; small |
| `Jean-Baptiste/financial_news_sentiment` | ~2,000 (1.5k/267) | `title,summary_detail,…,topic(int),labels(int)` | 3-class (verify int→name from a preview; `topic` auto-generated) | **MIT ✅** | **Only real *news-article* text** → best for the agent's "dated news batch" ingest |

### Derived / convenience sets — NC-by-inheritance or unclear ⚠️
- `FinanceInc/auditor_sentiment` — 4,840 (3,877 tr / 969 test, **ready split**), `{0:neg,1:neu,2:pos}`. **No license on card ⚠️ + relabelled PhraseBank → NC carries over.** Convenient split only.
- `nickmuchi/financial-classification` — PhraseBank+Kaggle merge, 4,600/506. **No license ⚠️ + embeds PhraseBank (NC).**
- `maguid28/combined_financial_phrasebank_twitter_news_sentiment` — tagged apache-2.0 but **bundles PhraseBank → tag does not override NC; treat as NC ⚠️.**
- `flwrlabs/fingpt-sentiment-train` (MIT mirror of FinGPT, ~76k) — larger pool but **aggregates PhraseBank+FiQA+Twitter → may transitively carry NC ⚠️.**

### Vietnamese dataset — FLAGGED EXTENSION
- `duong2110/finance-sentiment-vietnamese` — **the only genuine VN finance set.** 3,729 (2,990/369/370, pre-split), `text`(str)+`sentiment`(int 0/1/2), **already word-segmented → PhoBERT-ready.** But: very new (Jun 2026), **0 likes, single uploader, no card, NO license ⚠️, label legend unverified** (plausibly `{0:neg,1:neu,2:pos}` — confirm empirically). **Flagged extension only.** No canonical VN financial-sentiment benchmark exists on the Hub.

**Dataset license bottom line:** primary `takala/financial_phrasebank` = **NC** (cite, academic-only, flag in repo). Clean MIT substitutes for any commercial-clean run = `zeroshot/twitter-financial-news-sentiment` + `TheFinAI/fiqa-sentiment-classification` + `Jean-Baptiste/financial_news_sentiment`.

---

## 4. Market-correlation approach (observational, significance-gated)

**Default = the synthetic correlated price series (offline; §5).** Real index data is an **optional, flag-gated, pull-at-runtime, never-committed** demo, because **every real route is redistribution-restricted**:

| Source | Coverage | Tool license | **Data license — FLAG** |
|---|---|---|---|
| `yfinance` | `^GSPC` (S&P 500), `^VNINDEX` (VN, flaky on Yahoo) | Apache-2.0 | **Yahoo data = personal/research only; redistribution prohibited ⚠️. Pull at runtime; never commit CSVs.** |
| Stooq (`pandas-datareader`) | `^SPX`, `^VNI` (VN-Index), FX | BSD | **No redistribution right ⚠️; no adj-close; ~5y depth.** |
| FRED `SP500` | S&P 500 level | BSD | **S&P DJI "Copyrighted — Pre-Approval Required" ⚠️. Do NOT redistribute.** |
| **vnstock** | **VN-Index, VN30, HNX, UPCOM** (TCBS/SSI) | proprietary | **NON-COMMERCIAL / personal-research only ⚠️.** The practical real VN-Index route; vendor explicitly says "not for trading decisions" — matches P21's framing. |

**HF price datasets** are per-constituent OHLCV, never a clean index series: redistributable = `will4381/sp500-2year-daily` (**MIT ✅**, OHLCV+news, 2y) and `KrossKinetic/SP500-Financial-News-Articles-Time-Series` (**MIT ✅**, news only). **No license-clean VN-Index OHLCV exists on HF** (`annguyen0303122/vnindex-training` is unlicensed + feature-engineered ⚠️ — avoid). For a committable "real-ish" static sample, only `will4381/sp500-2year-daily` (MIT) is safe.

**Correlation methods (descriptive, never trading signals):**
1. **Stationarity first** — correlate **log-returns** `r_t = ln(P_t/P_{t−1})` vs the sentiment index, **never raw price levels** (spurious).
2. **Contemporaneous** — **Pearson** + **Spearman** (rank, fat-tail-robust, preferred) with **p-value + 95% CI + n**.
3. **Lead-lag cross-correlation** — `corr(sentiment_{t−k}, return_t)` for `k ∈ [−5,+5]` (`market.max_lag=5`); report lag of peak `|r|` (k>0 ⇒ sentiment *leads*; k<0 ⇒ returns lead / reverse causality).
4. **Granger causality** (statsmodels) — **descriptive note only**, framed as predictive-temporal, **not** structural causation.
5. **Event-study windows** — average index return over `[−3,+3]` days around detected shift dates (CAR-style, descriptive).
6. **Significance gating = the abstention hook** — agent reports **"no reliable signal"** when `|r| < market.min_abs_corr (0.2)`, `p > market.significance_alpha (0.05)`, or `n < ~30` aligned points. State multiple-lag multiple-comparison risk (Bonferroni), regime breaks, small-sample fragility, and **correlation ≠ causation** in the dashboard.

---

## 5. OFFLINE SYNTHETIC SPINE (the no-torch / no-network default; mirrors P11/P12/P18)

The spine lets `classify → aggregate → correlate → agent → eval → tests` run **deterministically with no torch and no network**, isolating the trainable classifier as the only "real" measured component. Components (under `src/finsent/data/`):

1. **Templated financial-news generator** (`synth_news.py`) — builds dated headlines from a **finance lexicon** (`lexicon.py`) with an **embedded gold sentiment label**. Headlines carry **implicit finance sentiment** ("missed estimates", "guidance cut", "beats", "headwinds") so the lexicon/stub classifier is non-trivial. Emits `n_news=1200` items across `n_days=180` trading days, `seed=42` (locked in `DataConfig`).
2. **Correlated synthetic price series** — returns are a function of **lagged** aggregated sentiment plus noise:
   **`return_t = β · sentiment_{t−1} + ε_t`, ε ~ N(0, σ²)`.**
   The lag **bakes in a known lead-lag ground truth** so the correlation/lead-lag/Granger/event-study code is **unit-testable against a known answer** (assert detected peak lag ≈ 1; assert `sign(r) = sign(β)`). Include a **`β = 0` control** to assert the agent correctly **ABSTAINS** (no spurious signal). Default path depends on **no external price file**.
3. **Lexicon / stub classifier** — a deterministic finance-lexicon scorer that returns calibrated-ish pseudo-probabilities, so the whole agent (incl. abstention) runs offline and tests cover the no-model branch.

This is the canonical CI/test path; `use_hf=False` and `price_source="synthetic"` are the locked defaults.

---

## 6. Metric set + baselines

**A. Classification (3-class, neutral-heavy imbalance):**
- **Headline: Macro-F1** (primary) **+ Accuracy.** Macro-F1 leads because neutral dominates (~59%) and accuracy alone misleads.
- **Per-class P/R/F1** (neg/neu/pos) — required; negatives are rare and most decision-relevant. **Weighted-F1** secondary. **Confusion matrix** (neu↔pos and neu↔neg are the diagnostic story).
- **Calibration: ECE** + reliability diagram (+ optional MCE, Brier), grounded in Guo et al. 2017 (arXiv:1706.04599); **temperature scaling** as the standard fix. **Overconfidence in finance is dangerous** → ECE + abstention are core, not optional. (FinSen / Focal Calibration Loss, arXiv:2408.01005, is a finance-specific precedent.)
- **Abstention metrics:** risk-coverage curve, accuracy-on-accepted, abstention rate at the chosen threshold — the agentic value-add.

**B. Correlation / market lens:** Pearson **r** + Spearman **ρ** vs **returns** (not levels), always with **p-value + n**; lead-lag cross-correlation over `k∈[−5,+5]` (report peak-|r| lag); **significance gating** (`p>0.05` ⇒ abstain, Bonferroni across lags); optional Granger + rolling-window correlation (instability).

**C. Shift / regime detection:** report change-points (rolling-mean ± k·σ, `aggregate.shift_zscore=1.5`, or CUSUM) validated qualitatively vs known events; descriptive (log precision of flagged shifts if event labels exist).

**Baselines (expected ordering: majority < general lexicon < LM lexicon ≈ TF-IDF+SVM < zero-shot FinBERT < fine-tuned FinBERT):**
1. **Majority-class** ("neutral") — imbalance floor.
2. **TF-IDF + LinearSVC** and **TF-IDF + LogReg** — the required classical baselines.
3. **Loughran-McDonald lexicon** — the domain-correct finance dictionary. **⚠️ NOT on HF** — source from Notre Dame SRAF (sraf.nd.edu), free academic use, attribution required. (VADER can stand in for the synthetic spine; LM is the domain-correct one.)
4. **Zero-shot FinBERT** — `ProsusAI/finbert`, `yiyanghkust/finbert-tone`, `mrm8488/distilroberta-…` (with the §2 remaps).
5. **Fine-tuned FinBERT (the trainable core)** — the measured system that should beat all of the above (target Macro-F1 ~0.80–0.86 on the harder configs; ~0.97 acc on `allagree`).

---

## 7. The 5-decision AGENT design (≥5 decision points; thresholds in `AgentConfig` D1–D5)

| # | Decision | Gates on (intermediate signal) | Locked threshold | Outcome on fail |
|---|---|---|---|---|
| **D1** | **Ingest gate** | batch size + text validity | `min_articles=5`, `min_chars=10` | refuse batch → "insufficient input" |
| **D2/D3** | **Classify + calibrated abstention** | per-article **top-prob** + **top1−top2 margin** | `abstain_min_conf=0.45`, `abstain_min_margin=0.10` | mark "uncertain", **exclude from the index** |
| **D4** | **Aggregate + shift gate** | fraction of windows with enough confident articles; window→window z-score | `min_index_coverage=0.4`, `min_articles_per_window=3`, `shift_zscore=1.5` | report "low-coverage index" / no shifts claimed |
| **D5** | **Market-correlate + report gate** | `|r|` + p-value (+ n) of sentiment↔return correlation | `require_significant_corr=True`, `min_abs_corr=0.2`, `significance_alpha=0.05`, `max_lag=5` | **ABSTAIN: "no reliable correlation"** |

Optional cloud "brain" (`llm_fallback_enabled=False` by default — the agent runs fully on deterministic rules; `claude-haiku-4-5` only if a key is set). **Value-add over a plain classifier = calibrated abstention + temporal aggregation + the significance-gated market-correlation lens.**

---

## 8. The 10 Section-I documentation topics

1. **Problem & business framing** — financial-news sentiment, the sentiment index, and the observational market-correlation enhancement (non-advice).
2. **Data** — Financial PhraseBank (configs/agreement, **NC license**), MIT cross-domain sets, the synthetic spine; label scheme & imbalance.
3. **Model** — FinBERT-family core (`ProsusAI/finbert`), per-model id2label remaps, fine-tuning recipe.
4. **Baselines** — majority, TF-IDF+SVM/LogReg, Loughran-McDonald, zero-shot FinBERT.
5. **Temporal aggregation & shift detection** — windowing, smoothing, z-score/CUSUM change-points.
6. **Market correlation** — returns vs sentiment, Pearson/Spearman/lead-lag/Granger, significance gating, price-source licensing.
7. **The agent** — D1–D5 decision points, calibrated abstention, the intermediate signal each gate uses.
8. **Metrics & calibration** — Macro-F1/per-class/ECE/temperature scaling/risk-coverage + correlation r/p/lag.
9. **Offline synthetic spine & testing** — generator, `r_t=β·sent_{t−1}+ε`, known-answer + β=0 control tests, CI.
10. **Ethics, limitations & licensing** — observational-only, correlation≠causation, NC/restricted-data flags, Vietnamese as a flagged extension.

---

## 9. REUSE map (from the other 20 projects) + what is NEW

**Reused (do not reinvent):**
- **P11 (Fake-News Detection)** — the **transformer-vs-TF-IDF classifier** pattern, **calibration/ECE + temperature scaling + abstention** harness, the repo/notebook/docs template. P21's classifier track is a direct sibling (finance 3-class instead of fake/real).
- **P12 (Drift Monitoring)** — **drift/monitoring** scaffolding reused for **sentiment-shift / regime detection** and the index-coverage gate (`monitoring/`).
- **P18 (Temporal KG-QA)** — the **temporal/time-series** handling reused for the **dated-news → windowed sentiment index** alignment and look-ahead-safe joins.
- **Standard templates (P02 exemplar)** — repo layout (`app/ configs/ data/ deploy/ docs/ models/ notebooks/ scripts/ src/ tests/`, Dockerfile, Makefile, pyproject, requirements + `requirements_colab.txt`), model registry, config dataclasses, logging, autoreport, grading.

**NEW in P21:**
- **Financial-domain sentiment** (FinBERT family, finance lexicon incl. **implicit** sentiment, neutral-heavy imbalance).
- The **temporal sentiment-index aggregation** layer (per-article → daily/weekly index) and finance **shift detection**.
- The **market-correlation lens** — returns vs sentiment, **lead-lag cross-correlation + Granger + event-study**, with **statistical-significance gating** as a first-class abstention trigger.
- The **synthetic correlated price series** `r_t = β·sent_{t−1} + ε_t` with a **baked-in known lead-lag ground truth** (+ β=0 control) — a new offline-testability device beyond P11/P12's classifier-only synthetic data.
- The **sentiment-vs-market dashboard** overlay.

---

## 10. Ethics framing

- **Observational only — NOT investment advice.** The market-correlation lens is **historical / descriptive**; the system makes **no recommendation, forecast, or trade signal**, and emits no auto-action. State this on every report and the dashboard.
- **Correlation ≠ causation.** Lead-lag and Granger results are **statistical temporal** observations, never structural causation; acknowledge reverse causality (news-follows-price) and confounders (macro events drive both sentiment and returns).
- **Calibration & overconfidence.** Overconfidence in finance is dangerous → ECE + temperature scaling + **calibrated abstention** are core; the agent **abstains** on low-confidence articles and on weak/insignificant correlations rather than overclaiming.
- **Significance gating against spurious signals.** Multiple-lag comparisons (Bonferroni), small-sample fragility, and non-stationarity/regime breaks are disclosed; the agent reports "no reliable signal" instead of a misleading number.
- **Label subjectivity & data limits.** PhraseBank's investor-perspective labels and agreement configs are a modeling choice (report which config); neutral-heavy imbalance handled via Macro-F1 + class weights, not accuracy.
- **Licensing honesty.** Financial PhraseBank (and derivatives) are **CC-BY-NC-SA-3.0 — non-commercial**: cited, academic-use-only, flagged in the repo; real market prices (Yahoo/Stooq/FRED-S&P/vnstock) are **redistribution-restricted** → pulled at runtime, never committed; only derived correlation outputs/plots are stored. **Vietnamese is an explicitly flagged extension** resting on a single unvalidated, unlicensed community dataset and a self-fine-tuned PhoBERT — English is the verified default. **Leakage discipline:** align each news item to the *next* tradable return and use only past data for any rolling statistic.
