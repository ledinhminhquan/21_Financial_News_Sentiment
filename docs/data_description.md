# P21 — Data Description

**Project:** Financial News Sentiment Analysis + Market Correlation (`finsent`)
**Author:** Le Dinh Minh Quan (23127460) · NLP in Industry — Final Assignment (21st / custom project)

This document describes every data asset P21 touches: the canonical labelled sentiment corpus, the alternative/derived corpora (and exactly why each is flagged), the synthetic generator that serves as the **default offline spine**, the real market-price routes used only for opt-in runtime demos, and the Vietnamese extension. It is written against the locked design brief; the label scheme it assumes is **load-bearing** and identical everywhere in the codebase.

> **Canonical label order (load-bearing — matches `config.py`):** `0 = negative · 1 = neutral · 2 = positive`.
> **Per-article numeric score:** `negative = −1 · neutral = 0 · positive = +1`.
> **Aggregated sentiment index** for a window = the **mean per-article score** of the confident articles in that window (range `[−1, +1]`).
>
> ⚠️ **Never map model predictions by integer index.** Each upstream model ships a *different* native `id2label` (ProsusAI/finbert is positive-first; yiyanghkust/finbert-tone is neutral-first). Always remap **by label name** into the canonical order above. A silent index mismatch corrupts every downstream score, index value, shift, and correlation.

---

## 1. Data at a glance

| Asset | Role | License | Default? |
|---|---|---|---|
| **Synthetic generator** (`data/synth_news.py` + `data/lexicon.py`) | Offline spine: dated headlines + embedded gold label + correlated price series | In-repo (project) | ✅ **Default for CI / tests / offline demo** |
| **`takala/financial_phrasebank`** (`sentences_allagree`) | Canonical labelled training/eval corpus for the trainable classifier | ⚠️ **CC-BY-NC-SA-3.0 — NON-COMMERCIAL** | Default *real* corpus (academic use only) |
| `zeroshot/twitter-financial-news-sentiment` | Commercial-clean alt + domain-shift robustness slice | MIT ✅ (but ⚠️ **label ids swapped**) | No |
| `TheFinAI/fiqa-sentiment-classification` | Aspect-based extra eval slice | MIT ✅ (⚠️ continuous score → must bin) | No |
| `Jean-Baptiste/financial_news_sentiment` | Only real **news-article** text → agent ingest realism | MIT ✅ | No |
| `FinanceInc/auditor_sentiment`, `nickmuchi/...`, `flwrlabs/fingpt-sentiment-train`, etc. | Convenience splits / larger pools | ⚠️ **NC-by-inheritance / unclear** | No |
| Real prices (yfinance / Stooq / FRED / vnstock) | Optional real market overlay | ⚠️ **Redistribution-restricted** | No (pull at runtime, never commit) |
| `duong2110/finance-sentiment-vietnamese` | Vietnamese extension corpus | ⚠️ **No license / unverified** | No (flagged extension) |

**Bottom line:** the **synthetic spine is the locked default** (`use_hf=False`, `price_source="synthetic"`), specifically *because* the canonical corpus is non-commercial and every real price route is redistribution-restricted. The synthetic data ships in the repo and powers all deterministic CI; the real corpora/prices are pulled on demand for the measured FinBERT run and never committed.

---

## 2. Canonical labelled corpus — Financial PhraseBank ⚠️ NON-COMMERCIAL

**HF id:** `takala/financial_phrasebank` · Malo et al. 2014, *"Good debt or bad debt: Detecting semantic orientations in economic texts"* (arXiv:1307.5336).

This is the de-facto standard 3-class financial-sentiment benchmark and the corpus the trainable core (`ProsusAI/finbert`, fine-tuned to the fixed `{0:neg,1:neu,2:pos}` head) is trained and reported on.

### 2.1 License — FLAG LOUDLY ⚠️

> **`takala/financial_phrasebank` is licensed CC-BY-NC-SA-3.0 — NON-COMMERCIAL with ShareAlike.**
> - **NC:** usable to train and report on **for coursework, with citation**. **NOT shippable in a commercial product.**
> - **SA (ShareAlike) + BY (Attribution):** any redistributed derivative **inherits NC + ShareAlike** and must credit Malo et al. 2014. This is *why* several "convenience" datasets below are themselves NC even when their HF card claims otherwise.
> - **Consequence in this repo:** PhraseBank is **cited, academic-use-only, and flagged**. We **do not commit** the corpus or any model weights fine-tuned on it as a redistributable product asset; the offline spine (§4) carries no such restriction and is the default.

### 2.2 Schema, configs, sizes, splits

| Field | Type | Notes |
|---|---|---|
| `sentence` | string | A single financial sentence (investor-perspective). |
| `label` | ClassLabel | `{0:negative, 1:neutral, 2:positive}` — **already canonical**, no remap needed. |

The corpus is published as **four overlapping configs** distinguished by inter-annotator **agreement level**. You must report which config you used, because scores are *not* comparable across them.

| Config | Rows | Agreement | Use in P21 |
|---|---|---|---|
| **`sentences_allagree`** | **2,264** | 100% annotator agreement (cleanest) | ✅ **Locked headline config** (`data.sentiment_config`) |
| `sentences_75agree` | 3,453 | ≥75% | Reported for literature comparability |
| `sentences_66agree` | 4,217 | ≥66% | Optional |
| `sentences_50agree` | 4,846 | ≥50% (max data) | Optional / hardest |

- **Class balance:** strongly **neutral-heavy (~59% neutral)** — this drives the metric choice (Macro-F1 primary, not accuracy) and the agent's calibrated abstention.
- **Splits:** the corpus ships as a **single `train` split only (~4,840 rows total across configs)** — there is **no provided validation/test split**. P21 makes its **own stratified split** (seed-locked) so the neutral/positive/negative ratio is preserved in every fold; the split is recorded for reproducibility.
- **Difficulty signal (for honest reporting):** FinBERT-family models reach ~**0.97–0.98 accuracy on `allagree`** but only ~**0.85–0.88 on `50agree`**. Headlining `allagree` therefore reports the clean ceiling; `75agree` is also reported for comparability with the literature.

### 2.3 Loading caveat

Load with `load_dataset("takala/financial_phrasebank", "sentences_allagree", trust_remote_code=True)`. The HF **Dataset Viewer 500s** on this repo (it ships a custom loader, no parquet), so the schema/labels above come from the dataset card + the Malo et al. paper, confirmed by a live load — **not** from the (broken) web viewer. This is expected, not an error.

---

## 3. Alternative & derived corpora (all flagged)

These are **not** the default. They exist for (a) commercial-clean substitution, (b) domain-shift robustness, (c) real news-article ingest realism, or (d) larger training pools — each with a caveat.

### 3.1 Clean-license substitutes (MIT) — but each has a trap

- **`zeroshot/twitter-financial-news-sentiment`** — MIT ✅, 11,932 rows (9.5k train / 2.4k val; **no test split**), fields `text`, `label`.
  ⚠️ **Label ids are SWAPPED vs ours.** Native `{0:Bearish, 1:Bullish, 2:Neutral}` must be **remapped by name** to canonical: `Bearish→0:neg`, `Bullish→2:pos`, `Neutral→1:neu` (i.e. the `0` and `1` ids are swapped relative to PhraseBank). Also: these are **tweets, not formal news** — useful precisely as a **domain-shift / robustness slice**, not as a like-for-like PhraseBank replacement.

- **`TheFinAI/fiqa-sentiment-classification`** (FiQA Task 1) — MIT ✅, 1,173 rows (822/117/234), fields include `sentence`, `target`, `aspect`, `score` (float in `−1..1`), `type`.
  ⚠️ **Continuous score → must be binned** into the 3-class scheme: `score < −0.1 → negative`, `score > +0.1 → positive`, else `neutral`. Small; aspect-based; used as an extra eval slice only.

- **`Jean-Baptiste/financial_news_sentiment`** — MIT ✅, ~2,000 rows (≈1.5k / 267), fields `title`, `summary_detail`, …, `topic` (int, auto-generated), `labels` (int, 3-class).
  ✅ **The only set with real *news-article* text** (title + summary), so it is the best fit for exercising the agent's "dated news batch" **ingest** path. The int→name legend should be verified from a live preview; `topic` is an auto-generated artifact, not a sentiment field.

### 3.2 Derived / convenience sets — NC-by-inheritance or unclear ⚠️

These are convenient (e.g. they ship a ready train/test split) but are **flagged** because they embed PhraseBank and therefore inherit its NC+SA terms — an `apache-2.0` *tag* on such a set does **not** override the inherited NC license.

- `FinanceInc/auditor_sentiment` — 4,840 (3,877 train / 969 test, **ready split**), `{0:neg,1:neu,2:pos}`. ⚠️ **No license on card + relabelled PhraseBank → NC carries over.** Use the split for convenience only, under the same academic-use posture.
- `nickmuchi/financial-classification` — PhraseBank + Kaggle merge, 4,600 / 506. ⚠️ **No license + embeds PhraseBank (NC).**
- `maguid28/combined_financial_phrasebank_twitter_news_sentiment` — tagged `apache-2.0` but **bundles PhraseBank → the tag does not override NC; treat as NC.** ⚠️
- `flwrlabs/fingpt-sentiment-train` (MIT mirror of FinGPT, ~76k) — a larger training pool, but it **aggregates PhraseBank + FiQA + Twitter**, so it **may transitively carry NC.** ⚠️ Treat with the same caution.

**Substitution rule:** if a commercial-clean run is ever needed, the only safe combination is the MIT trio — `zeroshot/twitter-financial-news-sentiment` + `TheFinAI/fiqa-sentiment-classification` + `Jean-Baptiste/financial_news_sentiment` (with the remap/binning above) — **never** any PhraseBank-derived set.

---

## 4. The synthetic generator — why it is the offline default, and how it works

Because the canonical corpus is **NC** and every real price route is **redistribution-restricted**, the committed, reproducible, CI-safe default is a **synthetic spine** (mirrors the embedded-gold pattern proven in P11/P12/P18). It lets the whole pipeline — `classify → aggregate → shift-detect → correlate → agent → eval → tests` — run **deterministically with no torch and no network**, and it isolates the trainable classifier as the *only* "real" measured component (aggregation, shift detection, and correlation are deterministic algorithms, not learned, so a synthetic spine can fully exercise them against a **known answer**).

Components live under `src/finsent/data/` and are seed-locked in `DataConfig` (`seed=42`).

### 4.1 Latent "market mood" → headline label distribution + embedded gold

`synth_news.py` first draws a **smooth latent daily "market mood"** signal over the simulated horizon. That mood drives each day's **headline sentiment-label distribution** (kept **neutral-heavy**, like PhraseBank). Headlines are then assembled from a **finance lexicon** (`lexicon.py`) carrying **implicit** finance sentiment ("missed estimates", "guidance cut", "beats", "headwinds") so that:

- the **gold label is embedded** in the construction and is **exactly recoverable** (the lexicon/stub classifier is non-trivial — it must read implicit cues, not keyword polarity alone), and
- a deterministic **lexicon / stub classifier** can return calibrated-ish pseudo-probabilities, so the **entire agent (including calibrated abstention) runs offline** and tests cover the no-model branch.

**Default volume (locked in `DataConfig`):** `n_news = 1200` dated headline items spread across `n_days = 180` trading days, `seed = 42`. The per-article gold labels follow the canonical `{0:neg,1:neu,2:pos}` scheme with the per-article scores `−1 / 0 / +1`.

### 4.2 Correlated price series — a baked-in, recoverable lead-lag

The **same latent mood** also drives a synthetic stock-index **return** series (returns, not price levels — see §5), with a **deliberate lead-lag**:

```
return_t = β · sentiment_index_{t − lag} + ε_t ,   ε_t ~ N(0, σ²)
```

So the **daily aggregated sentiment index LEADS the price by `lag` days** — a *genuine, recoverable* correlation with a **known ground truth**. This makes the market-correlation / lead-lag / event-study code **unit-testable against the right answer**: tests assert the detected peak lag matches the baked-in `lag` and that `sign(r) = sign(β)`.

### 4.3 The β = 0 control — the abstention test

The generator also emits a **`β = 0` control** price series that has **no link** to sentiment. This is the negative test for the agent's significance gate: on the control, the agent must **correctly report "no meaningful correlation"** and **not hallucinate a signal**. Together the two series validate both halves of the correlation lens: it *finds* the real signal and it *abstains* on noise.

### 4.4 Verified offline behaviour

Running the pipeline purely on the synthetic spine (lexicon classifier + synthetic prices) reproduces:
- classification **accuracy ~0.93, Macro-F1 ~0.93** (the lexicon scorer on embedded-gold headlines);
- the agent **recovers the baked-in lead-lag** (sentiment leads returns ~**2 days**, **r ~0.44**);
- the **β = 0 control reports `no_correlation`** (no hallucinated signal);
- all **5 agent decision points fire**.

These numbers are the offline acceptance targets; the real FinBERT-on-PhraseBank run is a separate, opt-in measurement.

---

## 5. Market-price data — observational, redistribution-restricted, pull-at-runtime

The correlation enhancement aligns the sentiment index against a **stock-index return series** (the project title references the Vietnamese market / VN-Index). This is **observational / historical** analysis only — **not** prediction, advice, or a trading signal.

**Default = the synthetic correlated price series of §4.2.** Real index data is an **optional, flag-gated, pull-at-runtime, never-committed** demo, because **every real route is redistribution-restricted**:

| Source | Coverage | Tool license | ⚠️ Data-license flag |
|---|---|---|---|
| `yfinance` | `^GSPC` (S&P 500), `^VNINDEX` (flaky on Yahoo) | Apache-2.0 | **Yahoo data = personal/research only; redistribution prohibited.** Pull at runtime; never commit CSVs. |
| Stooq (`pandas-datareader`) | `^SPX`, `^VNI` (VN-Index), FX | BSD | **No redistribution right; no adjusted close; ~5y depth.** |
| FRED `SP500` | S&P 500 level | BSD | **S&P DJI "Copyrighted — Pre-Approval Required." Do NOT redistribute.** |
| **vnstock** | VN-Index, VN30, HNX, UPCOM (TCBS/SSI) | proprietary | **NON-COMMERCIAL / personal-research only.** The practical real VN-Index route; vendor explicitly says "not for trading decisions" — matches P21's framing. |

**Committable real sample:** HF price datasets are per-constituent OHLCV, never a clean index series. The only license-clean, committable "real-ish" static sample is `will4381/sp500-2year-daily` (**MIT**, OHLCV + news, 2y); `KrossKinetic/SP500-Financial-News-Articles-Time-Series` (MIT) is news-only. **No license-clean VN-Index OHLCV exists on HF** (`annguyen0303122/vnindex-training` is unlicensed + feature-engineered → avoid).

**Why returns, not levels:** correlation is computed on **log-returns** `r_t = ln(P_t / P_{t−1})`, never raw price levels (which are non-stationary and produce spurious correlation). The market module reports Pearson **r** + **p-value** (a numpy t-approximation — no scipy dependency) and a **lead-lag cross-correlation** over `k ∈ [−max_lag, +max_lag]` (`max_lag = 5`), then applies a **significance gate**: report a correlation only if `|r| ≥ min_abs_corr (0.2)` and `p < alpha (0.05)` (and enough aligned points), otherwise **abstain** with "no reliable correlation".

**Leakage discipline (recorded here so the data pipeline enforces it):** align each news item to the **next** tradable return, and use **only past data** for any rolling statistic.

---

## 6. Vietnamese — FLAGGED EXTENSION (English is the verified default)

There is **no validated Vietnamese *financial*-sentiment benchmark** on the Hub, and **no validated VN financial-sentiment *model*** (the one candidate, `Boon0710/phoBert-...`, is an empty auto-card with no `id2label` and no license — unusable). English is therefore the **verified, measured default**; Vietnamese is an **explicitly flagged extension**.

**Candidate VN corpus (extension only):**
- `duong2110/finance-sentiment-vietnamese` — the only genuine VN finance set: **3,729 rows (2,990 / 369 / 370, pre-split)**, fields `text` (str) + `sentiment` (int 0/1/2), **already word-segmented → PhoBERT-ready.**
  ⚠️ **Flags:** very new (Jun 2026), **0 likes, single uploader, no card, NO license, label legend unverified** (plausibly `{0:neg,1:neu,2:pos}` — **confirm empirically** before use).

**VN backbone (must self-fine-tune; no ready finance model exists):**
- `vinai/phobert-base` — **MIT ✅** (the clean, standard VN backbone).
- `vinai/phobert-base-v2` — **AGPL-3.0 ⚠️** (copyleft / network clause; academic-OK, product-hostile).
- `wonrax/phobert-base-vietnamese-sentiment` — MIT ✅ but **general** (not finance) sentiment — stopgap reference only.

State plainly in any VN run that it rests on a **single unvalidated, unlicensed community dataset** and a **self-fine-tuned PhoBERT** — it is not on par with the English measured path.

---

## 7. Splits, sizes & reproducibility summary

| Data | Total | Split provided? | What P21 does |
|---|---|---|---|
| Synthetic spine (default) | 1,200 news / 180 days | n/a (generated) | Deterministic, `seed=42`; gold labels + known lead-lag baked in |
| `financial_phrasebank` (`allagree`) | 2,264 | **No** (single `train`) | Own **stratified, seed-locked** split (preserves ~59% neutral) |
| `financial_phrasebank` (`75/66/50agree`) | 3,453 / 4,217 / 4,846 | No | Optional; report config used |
| `twitter-financial-news-sentiment` | 11,932 | train/val (no test) | Remap labels by name; robustness slice |
| `fiqa-sentiment-classification` | 1,173 | 822/117/234 | Bin continuous score |
| `Jean-Baptiste/financial_news_sentiment` | ~2,000 | ~1.5k/267 | Agent ingest realism |
| `auditor_sentiment` (NC ⚠️) | 4,840 | 3,877/969 | Convenience split only |
| `duong2110/finance-sentiment-vietnamese` (⚠️) | 3,729 | 2,990/369/370 | Flagged VN extension |

**Reproducibility rules.** All synthetic data is regenerable from `DataConfig` (`seed=42`); the PhraseBank split is stratified and seed-locked and its row ids are recorded. Real corpora and real prices are **pulled at runtime and never committed**; only **derived** artifacts (the sentiment index, shift dates, correlation plots/outputs) are stored. The locked offline defaults are `use_hf=False` and `price_source="synthetic"`.

---

## 8. License & ethics quick-reference

- **Financial PhraseBank + all PhraseBank-derived sets → CC-BY-NC-SA-3.0 NON-COMMERCIAL.** Cited (Malo et al. 2014), academic-use-only, flagged. Not shippable commercially; derivatives inherit NC + ShareAlike.
- **MIT trio** (`twitter-financial-news-sentiment`, `fiqa-sentiment-classification`, `Jean-Baptiste/financial_news_sentiment`) → the only commercial-clean substitutes (with the documented remap/binning).
- **Real market prices** (Yahoo/Stooq/FRED-S&P/vnstock) → **redistribution-restricted**; pull at runtime, never commit; vnstock is additionally non-commercial.
- **Vietnamese** → unvalidated, unlicensed community data + self-fine-tuned PhoBERT → explicitly flagged extension, not the measured default.
- **Synthetic spine** → in-repo, unrestricted, deterministic → the default for CI, tests, and the offline demo, which is *why* it carries the project.
- **Framing reminder:** all market data feeds an **observational, significance-gated** correlation lens. **Correlation ≠ causation**; the system issues no recommendation, forecast, or trade signal.
