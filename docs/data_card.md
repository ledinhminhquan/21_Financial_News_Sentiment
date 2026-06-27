# P21 — Data Card · Financial News Sentiment + Market Correlation

**Project:** P21 — Financial News Sentiment Analysis + Market Correlation (`finsent`, folder `21_Financial_News_Sentiment`)
**Author:** Le Dinh Minh Quan (student 23127460) · NLP in Industry — Final Assignment (21st / custom project)
**Scope of this card:** every dataset, the offline synthetic generator, and the market-price series that feed P21 — their roles, schemas, label sets, licenses, provenance, and known biases.

> **READ FIRST — license posture.** P21 is an **academic deliverable**. The *canonical* labelled corpus (Financial PhraseBank) is **CC-BY-NC-SA-3.0 — NON-COMMERCIAL** and several derivatives inherit that. Every real market-price route is **redistribution-restricted**. Because of this, the **offline synthetic spine is the default training/CI path**, and **every non-commercial or unclear-license asset is flagged inline with ⚠️**. Nothing in this repo that carries an NC or redistribution restriction is committed or shipped commercially; restricted assets are pulled at runtime under their own terms, with citation, for coursework only.

---

## 0. Canonical label scheme (load-bearing — read before any table)

Every dataset below is **remapped into one internal order**. Mismatching this silently corrupts every downstream metric, the sentiment index, and the correlation verdict.

| Concept | Value |
|---|---|
| **Class label order** | `0 = negative · 1 = neutral · 2 = positive` |
| **Per-article numeric score** | `negative = −1 · neutral = 0 · positive = +1` |
| **Aggregated sentiment index** (per day/week window) | `mean(per-article score)` over confident articles in the window |

> **GOTCHA (load-bearing):** different sources use different label orderings. Financial PhraseBank is `{0:neg,1:neu,2:pos}` (already canonical); the Twitter set is `{0:Bearish,1:Bullish,2:Neutral}` (**0↔1 swapped, neutral last**); model heads differ too (`ProsusAI/finbert` is positive-first; `yiyanghkust/finbert-tone` is neutral-first). **Always remap by LABEL NAME, never by raw integer index.**

---

## 1. Dataset inventory at a glance

| Dataset (HF id) | Role in P21 | Rows | License | Flag |
|---|---|---|---|---|
| `takala/financial_phrasebank` (`sentences_allagree`) | **Primary labelled training/eval corpus** | 2,264 (config) / 4,840 (full) | CC-BY-NC-SA-3.0 | ⚠️ **NON-COMMERCIAL — flag loudly** |
| `zeroshot/twitter-financial-news-sentiment` | Domain-shift / robustness eval; commercial-clean alt | 11,932 | MIT | ⚠️ label **remap** (Bearish/Bullish swap) |
| `TheFinAI/fiqa-sentiment-classification` | Aspect-based extra eval slice | 1,173 | MIT | ⚠️ continuous score → must **bin** |
| `Jean-Baptiste/financial_news_sentiment` | Real **news-article** text for the agent's dated-batch ingest | ~2,000 | MIT | label int→name needs preview verification |
| `FinanceInc/auditor_sentiment` | Convenience pre-split (relabelled PhraseBank) | 4,840 | **None on card** | ⚠️⚠️ unclear + NC-by-inheritance |
| `nickmuchi/financial-classification` | PhraseBank+Kaggle merge | 4,600 | **None** | ⚠️⚠️ unclear + embeds NC PhraseBank |
| `maguid28/combined_…_phrasebank_twitter_news` | Combined pool | — | tagged apache-2.0 | ⚠️ tag does **not** override bundled NC |
| `flwrlabs/fingpt-sentiment-train` | Larger aggregated pool | ~76,000 | MIT (mirror) | ⚠️ aggregates PhraseBank/FiQA → may carry NC transitively |
| `duong2110/finance-sentiment-vietnamese` | Vietnamese **flagged extension** only | 3,729 | **None** | ⚠️⚠️ unclear, unvalidated, single uploader |
| **Synthetic generator** (`data/synth_news.py`) | **Default offline training/CI spine** | 1,200 news / 180 days | In-repo (project) | ✅ no external data; deterministic |
| Real market-price routes (Yahoo/Stooq/FRED/vnstock) | Optional runtime correlation demo | varies | All **redistribution-restricted** | ⚠️ pull at runtime, never commit |

**Bottom line:** the verified **default** is the **synthetic spine** (offline, no torch, no network, no license risk). The verified **primary real corpus** is `takala/financial_phrasebank` (NC, academic-only, cited). Clean MIT substitutes for any commercial-clean experiment are the Twitter, FiQA, and Jean-Baptiste sets.

---

## 2. `takala/financial_phrasebank` — primary labelled corpus ⚠️ NON-COMMERCIAL

| Field | Value |
|---|---|
| **HF id** | `takala/financial_phrasebank` |
| **Role** | The canonical labelled corpus used to **fine-tune the FinBERT-family classifier** and to report headline classification metrics |
| **Provenance** | Malo, Sinha, Korhonen, Wallenius & Takala (2014), *"Good debt or bad debt: Detecting semantic orientations in economic texts"* — arXiv:1307.5336. Sentences drawn from English financial news, hand-annotated by 16 finance/business annotators from an **investor's perspective** |
| **Size / splits** | 4,840 sentences total; **`train` split only** (you create the train/val/test split yourself — no official held-out test) |
| **Schema** | `sentence` (string) · `label` (ClassLabel) |
| **Label set** | `{0:negative, 1:neutral, 2:positive}` — **already canonical** (no remap needed) |
| **License** | **CC-BY-NC-SA-3.0 — NON-COMMERCIAL ⚠️⚠️ FLAG LOUDLY** |

### Configs (you MUST report which one you used)

| Config | Rows | Annotator agreement | Note |
|---|---|---|---|
| `sentences_allagree` | 2,264 | 100% agreement | **Locked headline config** (`data.sentiment_config`); cleanest benchmark |
| `sentences_75agree` | 3,453 | ≥75% | Report for literature comparability |
| `sentences_66agree` | 4,217 | ≥66% | — |
| `sentences_50agree` | 4,846 | ≥50% | Max data, hardest |

> **Agreement is not a free knob — it changes the number.** FinBERT scores ~0.97–0.98 accuracy on `allagree` but only ~0.85–0.88 on `50agree`. Numbers across configs are **not comparable**; always state the config.

### License flag (read carefully)

- **CC-BY-NC-SA-3.0** means: free for **non-commercial** use **with attribution**, and any redistributed derivative inherits **NC + ShareAlike**.
- **Permitted in P21:** training and reporting for coursework, with citation of Malo et al. (2014).
- **NOT permitted:** shipping the data (or any model/derivative that embeds it) in a commercial product, or redistributing a derivative under a more permissive license.
- This is **why the synthetic spine is the default** and why PhraseBank-derived weights are flagged, not bundled into the shippable artifact.

### Known biases & caveats

- **Neutral-heavy imbalance:** ~59% of sentences are neutral. Accuracy is misleading; P21 headlines **Macro-F1** and uses class weights. Negatives are the rarest and most decision-relevant class.
- **Annotator subjectivity:** labels are an **investor-perspective** judgment ("good/bad for an investor"), not an objective property of the text — a modeling choice, not ground truth. Agreement configs expose this directly.
- **US / English skew:** English financial news, predominantly large US/Western-market framing; not representative of Vietnamese or emerging-market news, retail/social tone, or non-English markets.
- **Sentence-level, not article-level:** single curated sentences, not full dated news articles — does not exercise multi-sentence or headline-vs-body tension.
- **Loader quirk:** load with `load_dataset("takala/financial_phrasebank", "sentences_allagree", trust_remote_code=True)`. The HF **Dataset Viewer 500s** on this repo (custom loader, no parquet) — the schema/labels above come from the card + paper, not the broken viewer.

---

## 3. Permissive cross-domain datasets (MIT — clean) for robustness & ingest

These are commercial-clean substitutes and domain-shift slices. They are **not** the headline training corpus but are used for robustness, an offline↔real bridge, and the agent's real-news ingest path.

### 3.1 `zeroshot/twitter-financial-news-sentiment` ⚠️ LABEL REMAP

| Field | Value |
|---|---|
| **Role** | Commercial-clean primary alternative + **domain-shift / robustness** test (tweets, not formal news) |
| **Size / splits** | 11,932 (≈9.5k train / 2.4k validation; **no test split**) |
| **Schema** | `text` (string) · `label` (int) |
| **Native label set** | `{0:Bearish, 1:Bullish, 2:Neutral}` |
| **REMAP to canonical** | **`Bearish(0) → neg(0)` · `Bullish(1) → pos(2)` · `Neutral(2) → neu(1)`** — i.e. **0/1 are swapped** vs PhraseBank, and neutral moves from last to middle. **Remap by name.** |
| **License** | **MIT ✅** |

**Known biases:** social-media register (cashtags, abbreviations, hype/sarcasm) differs sharply from curated news; "Bullish/Bearish" is a market-direction sentiment that is *not* identical to text polarity; English, US-equity-tweet skew. Useful precisely *because* it stresses domain shift.

### 3.2 `TheFinAI/fiqa-sentiment-classification` ⚠️ CONTINUOUS → BIN

| Field | Value |
|---|---|
| **Role** | Aspect-based extra eval slice |
| **Size / splits** | 1,173 (822 / 117 / 234) |
| **Schema** | `_id, sentence, target, aspect, score (float, −1..1), type` |
| **Label conversion** | **Continuous `score` → 3 bins:** `< −0.1 → negative` · `> +0.1 → positive` · else `→ neutral`. The bin thresholds are a P21 modeling choice; report them. |
| **License** | **MIT ✅** |

**Known biases:** small; aspect/target-conditioned sentiment (sentiment is *about an aspect*, not the whole sentence), so binning loses information; FiQA headlines + microblog mix.

### 3.3 `Jean-Baptiste/financial_news_sentiment` (real news-article text)

| Field | Value |
|---|---|
| **Role** | **The only real *news-article* text** here → best fit for the agent's "dated news batch" ingest path (titles + summaries, not single curated sentences) |
| **Size / splits** | ~2,000 (≈1.5k / 267) |
| **Schema** | `title, summary_detail, … , topic (int, auto-generated), labels (int)` |
| **Label set** | 3-class; **verify the int→name mapping from a live preview** before use (do not assume order); `topic` is auto-generated and not a P21 label |
| **License** | **MIT ✅** |

**Known biases:** scraped news headlines/summaries (publisher and topic skew); `topic` field is machine-generated; label legend must be confirmed empirically, not assumed.

---

## 4. Derived / convenience datasets — NC-by-inheritance or unclear ⚠️

These are convenient but carry license risk. **Use only with eyes open; prefer §2/§3 sources.**

| HF id | What it is | Size | License reality | Flag |
|---|---|---|---|---|
| `FinanceInc/auditor_sentiment` | Relabelled PhraseBank with a **ready train/test split** (3,877 / 969), `{0:neg,1:neu,2:pos}` | 4,840 | **No license on card** + relabelled PhraseBank → **NC carries over** | ⚠️⚠️ convenient split only |
| `nickmuchi/financial-classification` | PhraseBank + Kaggle merge (4,600 / 506) | 4,600 | **No license** + embeds PhraseBank | ⚠️⚠️ NC by inheritance |
| `maguid28/combined_financial_phrasebank_twitter_news_sentiment` | Combined PhraseBank + Twitter + news | — | Tagged **apache-2.0**, but **bundles PhraseBank → the tag does NOT override the underlying NC** | ⚠️ treat as NC |
| `flwrlabs/fingpt-sentiment-train` | MIT mirror of FinGPT sentiment (~76k) | ~76,000 | **MIT mirror**, but **aggregates PhraseBank + FiQA + Twitter** → may **transitively carry NC** | ⚠️ larger pool, license-uncertain |

> **Rule of thumb:** a permissive *tag* on a dataset that **bundles** PhraseBank does **not** launder the NC obligation. When in doubt, treat any PhraseBank-derived set as **NC + ShareAlike** and do not redistribute it.

---

## 5. Vietnamese — FLAGGED EXTENSION (English is the verified default)

> **There is NO validated Vietnamese *financial*-sentiment dataset or model on the Hub.** Vietnamese is an **explicitly flagged extension**, not the measured default. The project title references the Vietnamese market, but the verified, reported pipeline is **English**.

| HF id | Role | Size / splits | Schema | License | Flag |
|---|---|---|---|---|---|
| `duong2110/finance-sentiment-vietnamese` | The **only** genuine VN finance set | 3,729 (2,990 / 369 / 370, pre-split) | `text` (str) · `sentiment` (int 0/1/2) — **already word-segmented → PhoBERT-ready** | **None ⚠️⚠️** | Very new (Jun 2026), **0 likes, single uploader, no card, label legend UNVERIFIED** (plausibly `{0:neg,1:neu,2:pos}` — confirm empirically) |

**Backbone note (for the VN extension):** `vinai/phobert-base` is **MIT ✅** (the clean backbone to self-fine-tune); `vinai/phobert-base-v2` is **AGPL-3.0 ⚠️** (copyleft/network clause — academic-OK, product-hostile). State in docs that no validated VN financial-sentiment **benchmark** exists, so any VN result is preliminary and rests on a single unvalidated, unlicensed community dataset plus a self-fine-tuned PhoBERT.

---

## 6. Synthetic generator (`data/synth_news.py`) — the DEFAULT offline spine

The synthetic spine is the **canonical CI/test and offline-default path**: it lets `classify → aggregate → correlate → agent → eval → tests` run **deterministically with no torch and no network**, isolating the trainable classifier as the only "real" measured component. It carries **no external-data license risk**.

### 6.1 Determinism

- Fully **seeded** (`seed=42`, locked in `DataConfig`); same seed ⇒ byte-identical news, labels, and price series. This is what makes the correlation/lead-lag code **unit-testable against a known answer**.
- Locked defaults: `n_news = 1200` items across `n_days = 180` trading days; `use_hf = False`, `price_source = "synthetic"`.

### 6.2 The embedded-gold device (recoverable labels)

A smooth **latent daily "market mood"** drives each day's headline **sentiment-label distribution** (neutral-heavy, like PhraseBank). Headlines are templated from an in-repo **finance lexicon** (`data/lexicon.py`) so that the **gold sentiment label is embedded in and recoverable from the text**. Headlines deliberately carry **implicit finance sentiment** ("missed estimates", "guidance cut", "beats", "headwinds") so a lexicon/stub classifier is **non-trivial** rather than a giveaway.

### 6.3 The correlated-price device (baked-in lead-lag ground truth)

The stock-index **return** series is a function of **lagged** aggregated sentiment plus noise:

> **`return_t = β · sentiment_index_{t − lag} + ε_t`,  with `ε ~ N(0, σ²)`**

So the **daily aggregated sentiment index LEADS the price by `lag` days** — a genuine, **recoverable** correlation. This bakes in a known lead-lag ground truth, so the correlation / lead-lag / event-study code is **unit-testable**: assert the detected peak lag ≈ the baked-in `lag`, and assert `sign(r) = sign(β)`.

### 6.4 The β = 0 control (the abstention test)

A parallel **`β = 0` control** series has **no link** to sentiment. It exists so the agent's significance gate (D5) can be tested: on the control, the agent must correctly report **`no_correlation`** (no hallucinated signal). This is the decisive offline test that the significance gating works.

### 6.5 Lexicon / stub classifier

A deterministic finance-lexicon scorer (`data/lexicon.py`) returns calibrated-ish pseudo-probabilities, so the **entire agent (including abstention) runs offline** and tests cover the no-model branch.

### 6.6 Verified offline behavior

On the lexicon classifier + synthetic data: **Accuracy ~0.93, Macro-F1 ~0.93**; the agent **recovers the baked-in lead-lag** (sentiment leads returns ~2 days, `r ≈ 0.44`) and the **β=0 control reports `no_correlation`**; all 5 agent decisions fire.

### 6.7 Limitations vs real news (state plainly)

- Templated headlines from a finite lexicon are **far simpler** than real financial prose — no sarcasm, mixed signals within an article, entity-specific nuance, multi-sentence body, numbers-in-context, or evolving vocabulary.
- The sentiment→return relationship is **constructed and clean** (`linear + lagged + Gaussian noise`); real markets are non-stationary, fat-tailed, regime-switching, and confounded by macro events that drive **both** sentiment and returns.
- The synthetic class distribution **mimics** PhraseBank's neutral-heavy imbalance but does not reproduce real annotator subjectivity or genuine domain shift.
- **Purpose:** the synthetic spine validates that the *plumbing* (aggregation, shift detection, correlation, lead-lag, gating, abstention) is correct and the classifier is the only learned variable. It is **not** evidence about real-world market behavior, and **no real-market claim** may rest on it.

---

## 7. Market-price series — observational, redistribution-restricted ⚠️

The market side correlates **returns** (log-returns `r_t = ln(P_t / P_{t−1})`, never raw price levels — levels are spurious) against the aggregated sentiment index, using **Pearson r + p-value** (numpy t-approximation, no scipy) and **lead-lag cross-correlation** over lags `k ∈ [−max_lag, +max_lag]` (`max_lag = 5`), with **significance gating** (report a correlation **only** if `|r| ≥ min_abs_corr (0.2)` and `p < alpha (0.05)`, and enough aligned points; else "no meaningful correlation").

**Default = the synthetic correlated price series (§6).** Real index data is an **optional, flag-gated, pull-at-runtime, NEVER-committed** demo, because **every real route is redistribution-restricted**:

| Source | Coverage | Tool license | **Data terms — FLAG** |
|---|---|---|---|
| `yfinance` (Yahoo) | `^GSPC` (S&P 500), `^VNINDEX` (flaky on Yahoo) | Apache-2.0 | **Yahoo data = personal/research only; redistribution prohibited ⚠️.** Pull at runtime; never commit CSVs |
| Stooq (`pandas-datareader`) | `^SPX`, `^VNI` (VN-Index), FX | BSD | **No redistribution right ⚠️**; no adjusted close; ~5y depth |
| FRED `SP500` | S&P 500 level | BSD | **S&P DJI "Copyrighted — Pre-Approval Required" ⚠️.** Do NOT redistribute |
| **vnstock** | **VN-Index, VN30, HNX, UPCOM** (TCBS/SSI) | proprietary | **NON-COMMERCIAL / personal-research only ⚠️.** The practical real VN-Index route; vendor explicitly says **"not for trading decisions"** — matches P21's framing |

**Committable static samples (if a "real-ish" file is needed):** only `will4381/sp500-2year-daily` (**MIT ✅**, OHLCV + news, 2y) and `KrossKinetic/SP500-Financial-News-Articles-Time-Series` (**MIT ✅**, news only) are redistributable. **No license-clean VN-Index OHLCV exists on HF** (`annguyen0303122/vnindex-training` is unlicensed + feature-engineered ⚠️ — avoid).

**Handling rules:** real prices are pulled at runtime under their own terms; **only derived correlation outputs/plots are stored**, never the raw vendor series. **Leakage discipline:** align each news item to the **next** tradable return and use only past data for any rolling statistic.

---

## 8. Intended use

- **Academic coursework / research only.** P21 is a final-assignment deliverable demonstrating a financial-news sentiment classifier, a temporal sentiment index with shift detection, and an **observational, significance-gated** sentiment-vs-market correlation lens.
- **Permitted:** training and evaluating the sentiment classifier on the cited datasets (with attribution); running the synthetic spine freely; pulling real market data at runtime under each provider's terms for **historical, descriptive** correlation analysis; reporting correlation/lead-lag results **as observations**.
- **Calibration-aware:** low-confidence per-article predictions are **abstained** (D3: `abstain_min_conf = 0.45`, margin `< 0.10` excluded from the index) and weak/insignificant correlations are reported as **"no reliable signal"** rather than overclaimed — overconfidence in finance is dangerous.

## 9. Out-of-scope use (explicitly NOT permitted)

- **NOT investment advice, prediction, a forecast, or a trading signal.** The market-correlation lens is **historical / descriptive only**; the system makes **no recommendation and emits no auto-action**. State this on every report and the dashboard.
- **Correlation ≠ causation.** Lead-lag results are statistical-temporal observations, never structural causation; reverse causality (news-follows-price) and confounders (macro events drive both sentiment and returns) are real.
- **No commercial use of NC assets.** Financial PhraseBank and any PhraseBank-derived data/model are **non-commercial** — not for any product or paid service.
- **No redistribution of restricted data.** Real market series (Yahoo / Stooq / FRED-S&P / vnstock) must not be committed or republished; only derived outputs may be stored.
- **Not a Vietnamese-market product.** The VN path rests on a single unvalidated, unlicensed dataset and a self-fine-tuned PhoBERT — it is a flagged extension, not a verified result.
- **No use as a sole basis for any financial decision.** Period.

---

## 10. License flag summary (the ⚠️ index)

| Asset | License | Flag |
|---|---|---|
| `takala/financial_phrasebank` | CC-BY-NC-SA-3.0 | ⚠️⚠️ **NON-COMMERCIAL + ShareAlike** — academic-only, cite Malo et al. 2014 |
| `zeroshot/twitter-financial-news-sentiment` | MIT ✅ | clean — but **remap** Bearish/Bullish (0↔1 swap, neutral→middle) |
| `TheFinAI/fiqa-sentiment-classification` | MIT ✅ | clean — **bin** continuous score |
| `Jean-Baptiste/financial_news_sentiment` | MIT ✅ | clean — verify label int→name |
| `FinanceInc/auditor_sentiment` | None on card | ⚠️⚠️ unclear + NC-by-inheritance |
| `nickmuchi/financial-classification` | None | ⚠️⚠️ unclear + NC-by-inheritance |
| `maguid28/combined_…` | apache-2.0 (tagged) | ⚠️ tag does not override bundled NC |
| `flwrlabs/fingpt-sentiment-train` | MIT (mirror) | ⚠️ may transitively carry NC |
| `duong2110/finance-sentiment-vietnamese` | None | ⚠️⚠️ unclear, unvalidated, flagged extension |
| `vinai/phobert-base-v2` (VN backbone) | AGPL-3.0 | ⚠️ copyleft/network clause |
| Yahoo / Stooq / FRED-S&P / vnstock prices | redistribution-restricted | ⚠️ runtime-only, never commit |
| **Synthetic spine** (`data/synth_news.py`) | in-repo / project | ✅ no external license risk — **the default** |

---

## 11. Citation

- **Financial PhraseBank:** Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). *Good debt or bad debt: Detecting semantic orientations in economic texts.* Journal of the Association for Information Science and Technology / arXiv:1307.5336. **Licensed CC-BY-NC-SA-3.0 (non-commercial).**
- **Loughran-McDonald finance lexicon** (baseline; the full dictionary is **not on HF**) — source from Notre Dame SRAF (sraf.nd.edu), free academic use, attribution required.
- Real market data is © its respective provider (Yahoo / Stooq / S&P DJI via FRED / vnstock); used at runtime under each provider's terms, not redistributed.
