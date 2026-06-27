# P21 — Model Selection

**Project:** Financial News Sentiment Analysis + Market Correlation (`finsent`, folder `21_Financial_News_Sentiment`)
**Author:** Le Dinh Minh Quan (23127460) · NLP in Industry — Final Assignment (21st / custom project)
**Canonical label order (load-bearing, matches `config.py`):** `0 = negative · 1 = neutral · 2 = positive`. Per-article numeric score: `negative = −1 · neutral = 0 · positive = +1`. The aggregated sentiment index per window = mean per-article score.

> **License posture up front.** Every non-commercial / unclear-license asset below is flagged with ⚠️. The short version: the locked core model `ProsusAI/finbert` has **no license on its HF card** (Apache-2.0 lives only in the upstream GitHub repo) ⚠️; the canonical training corpus Financial PhraseBank is **CC-BY-NC-SA-3.0 — non-commercial** ⚠️; the cleanest fully-licensed model is `mrm8488/distilroberta-…` (Apache-2.0 ✅). This is an academic deliverable: NC assets are usable to train and report on with citation, but the repo's default runnable path is the **offline synthetic spine** so nothing NC or redistribution-restricted is required to demo P21.

---

## 1. What is actually being selected

P21 trains **exactly one** learned component: the **financial-news sentiment classifier**. Everything downstream — temporal aggregation into the sentiment index, z-score shift detection, and the Pearson / lead-lag market correlation — is deterministic algorithm, not a learned model. This is deliberate: isolating a single trainable component is what lets the offline synthetic spine measure the classifier as the only "real" moving part.

So "model selection" here means choosing:

1. the **trainable core** (the FinBERT-family classifier that is fine-tuned and shipped as the measured system),
2. the **fixed label head** and the **per-model `id2label` remap discipline** that keeps every model on one canonical order,
3. the **zero-shot reference models** used for comparison and as the offline↔real bridge,
4. the **classical baselines** the proposal explicitly requires (TF-IDF + linear, finance lexicon, majority, random),
5. the **fallback backbone** and the **Vietnamese extension** path.

The selection criteria, in priority order: **(a)** domain fit (finance text, neutral-heavy 3-class), **(b)** the proposal's explicit ask for FinBERT and a classical comparison, **(c)** license cleanliness (flag NC / unclear loudly), **(d)** calibration headroom (overconfidence in finance is dangerous — the model must support ECE + abstention), **(e)** CPU-friendliness so the whole pipeline runs offline.

---

## 2. Trainable core — `ProsusAI/finbert` (FinBERT)

**Decision: the locked core is `ProsusAI/finbert`, fine-tuned on Financial PhraseBank with a fixed `{0:neg, 1:neu, 2:pos}` head.** It is set as `model.base_model` in `config.py`.

| Property | Value |
|---|---|
| HF id | `ProsusAI/finbert` |
| Architecture | BERT-base, ~110M params, max sequence 512 |
| Native `id2label` | `{0:positive, 1:negative, 2:neutral}` ⚠️ **positive-first — must remap** |
| Pretraining | BERT-base further pretrained on a financial corpus, then sentiment-tuned on Financial PhraseBank |
| License | **None on the HF model card ⚠️**; Apache-2.0 in the upstream `ProsusAI/finBERT` **GitHub** LICENSE |
| Scale signal | de-facto standard FinBERT, 100M+ downloads |

**Why FinBERT, and why this one:**

- **The proposal asks for it.** FinBERT is the named, expected model for financial-sentiment work; choosing it gives the cleanest "FinBERT-family fine-tune" narrative and direct comparability to the published literature.
- **Domain fit.** It is pretrained on financial text and already sentiment-tuned on Financial PhraseBank — the exact corpus P21 fine-tunes on — so it starts from the right vocabulary and handles **implicit** finance sentiment ("missed estimates", "guidance cut", "beats", "headwinds") that a general-domain model misreads.
- **3-class native.** It is already a positive/negative/neutral model, matching P21's label scheme without head surgery (only a remap, see §3).
- **Ubiquity / reproducibility.** As the de-facto standard FinBERT (100M+ downloads), it is the most reproducible and comparable choice for an academic deliverable.

**⚠️ License flag (read this).** The `ProsusAI/finbert` **HF model card carries no license field**. The Apache-2.0 grant exists only in the upstream `ProsusAI/finBERT` **GitHub** repository's LICENSE file. For P21 this is acceptable for academic use, but the documentation **must cite the GitHub LICENSE, not the silent HF card**, and the repo's license notes must record that the HF card is silent. Do not assert "Apache-2.0" on the basis of the HF page alone.

**Backbone fallback.** If a fresh head is preferred (or `ProsusAI/finbert` is unavailable), the fallback base is **`distilbert-base-uncased`** — a clean, small, fast, well-licensed general backbone onto which a 3-class head is trained from scratch. It loses the finance-domain pretraining but keeps the pipeline running; it is the offline-friendly default backbone, not a finance specialist. (An optional in-domain alternative, `yiyanghkust/finbert-pretrain`, exists for training a fresh head on a finance-pretrained backbone, but it too has no HF-card license ⚠️.)

---

## 3. The fixed head + the load-bearing `id2label` remap

**This is the single most error-prone part of model selection, so it is locked as a rule, not a convention.**

P21 fixes one canonical internal order everywhere:

```
canonical id2label = {0: negative, 1: neutral, 2: positive}
canonical score    = {negative: -1, neutral: 0, positive: +1}
```

**The gotcha:** each FinBERT-family model on the Hub uses a *different* native `id2label`. A model's raw output index `argmax` therefore means different things across models, and mapping by **index** silently corrupts every prediction — a "positive" headline gets scored as "negative", which then poisons the sentiment index, the shift detection, and the market correlation downstream. The failure is silent because the code still runs and still produces numbers.

**The rule: map every model's prediction to the canonical order by LABEL NAME, never by index.** Each model's `id2label` was read from its actual `config.json`:

| HF id | Native `id2label` | Remap to canonical `{neg:0, neu:1, pos:2}` |
|---|---|---|
| `ProsusAI/finbert` | `{0:positive, 1:negative, 2:neutral}` ⚠️ positive-first | `pos→2, neg→0, neu→1` |
| `yiyanghkust/finbert-tone` | `{0:Neutral, 1:Positive, 2:Negative}` ⚠️ neutral-first | `neu→1, pos→2, neg→0` |
| `mrm8488/distilroberta-…` | `{0:neg, 1:neu, 2:pos}` ✅ already canonical | identity |
| `ahmedrachid/FinancialBERT-…` | `{0:neg, 1:neu, 2:pos}` ✅ already canonical | identity |
| TF-IDF / lexicon baselines | n/a (emit canonical directly) | identity |

The contrast that makes the rule load-bearing: **`ProsusAI/finbert` is positive-first while `yiyanghkust/finbert-tone` is neutral-first.** Two FinBERT models, two different index orders. Only a name-keyed remap is safe.

**The fine-tuned core uses a fixed head `{0:neg, 1:neu, 2:pos}`** so that — regardless of any base model's native order — the trained system always emits canonical ids directly, and every zero-shot reference is remapped *to* that same order before comparison. This guarantees the confusion matrix, per-class F1, the per-article ±1/0 scores, and the aggregated index are all on one consistent axis.

---

## 4. Zero-shot reference models (no training; comparison + offline↔real bridge)

These are not trained; they are run as-is to (a) sanity-check the fine-tuned core, (b) populate the zero-shot tier of the baseline ladder, and (c) bridge the offline synthetic spine to real model behavior.

| HF id | Arch / size | Native `id2label` | License | Role in P21 |
|---|---|---|---|---|
| **`mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis`** | DistilRoBERTa, **82.1M** | `{0:neg, 1:neu, 2:pos}` ✅ already canonical | **apache-2.0 ✅ (cleanest license)** | **Smallest, fastest, license-clean reference + fallback.** The model to reach for when license cleanliness matters. |
| `yiyanghkust/finbert-tone` | BERT-base | `{0:Neutral, 1:Positive, 2:Negative}` ⚠️ neutral-first — remap | None on HF ⚠️; Apache-2.0 upstream | Analyst-report "tone" reference; demonstrates the neutral-first remap |
| `ahmedrachid/FinancialBERT-Sentiment-Analysis` | BERT-base | `{0:neg, 1:neu, 2:pos}` ✅ | **None anywhere ⚠️⚠️** | Optional extra reference; **unlicensed — do not depend on it** |

**Why `mrm8488/distilroberta` is the designated clean fallback:** it is the only finance-sentiment model in the set whose **HF card actually declares Apache-2.0**, it is the smallest (82.1M, ~25% smaller than BERT-base), the fastest on CPU, and its native `id2label` is **already canonical** so it needs no remap. For any "must be license-clean" run, the core swaps from `ProsusAI/finbert` to this model with no other change.

(Excluded by design: `kk08/CryptoBERT` is binary `{neg, pos}` with **no neutral** class and crypto-only — it does not fit P21's 3-class general-news harness and is dropped.)

---

## 5. Baselines (the proposal-required classical comparison)

The proposal explicitly requires a **TF-IDF comparison** against the transformer. P21 implements a full baseline ladder so the fine-tuned FinBERT is measured against everything below it, not reported in isolation. All baselines emit the canonical `{0:neg, 1:neu, 2:pos}` order directly.

| Baseline | Implementation | Why it is here |
|---|---|---|
| **Random** | uniform over 3 classes | absolute floor |
| **Majority-class** ("always neutral") | constant predictor | **the imbalance floor** — neutral is ~59% of Financial PhraseBank, so any real model must beat "always neutral" on **Macro-F1**, not just accuracy |
| **TF-IDF + `LinearSVC`** | scikit-learn, fully offline | **the proposal-required classical baseline**; usually the stronger of the two linear models |
| **TF-IDF + `LogisticRegression`** | scikit-learn, fully offline | classical baseline that also yields near-calibrated probabilities, used in the **ECE / calibration** comparison against the transformer |
| **Finance LEXICON (Loughran-McDonald style)** | compact in-repo dictionary | **the domain-correct dictionary baseline** — finance words carry domain-specific polarity ("liability", "restructuring") that general lexicons get wrong |

**⚠️ Loughran-McDonald flag.** The full Loughran-McDonald financial sentiment dictionary is **NOT on the HF Hub**. It is distributed by the Notre Dame Software Repository for Accounting and Finance (SRAF, `sraf.nd.edu`) under free academic use with required attribution. P21 therefore ships a **compact in-repo finance lexicon in the Loughran-McDonald style** rather than redistributing the full dictionary; the docs cite SRAF as the source of the methodology. (A general lexicon such as VADER can stand in on the synthetic spine, but the LM-style lexicon is the domain-correct one and is the reported baseline.) The lexicon scorer also doubles as the **offline stub classifier** in the synthetic spine, returning calibrated-ish pseudo-probabilities so the whole agent — including calibrated abstention — runs with no torch and no network.

**Expected ordering (the comparison the proposal wants to see):**

```
random < majority(neutral) < general lexicon < LM lexicon ≈ TF-IDF+SVM
        < zero-shot FinBERT < fine-tuned FinBERT (the measured core)
```

**Primary metric = Macro-F1** (the head metric for this neutral-heavy 3-class problem) **+ Accuracy**, with per-class P/R/F1, weighted-F1, confusion matrix, and **ECE** (calibration). On the verified offline path (LM-style lexicon classifier + synthetic spine) the system reaches **acc ~0.93, Macro-F1 ~0.93**; the target for the fine-tuned core is Macro-F1 ~0.80–0.86 on the harder PhraseBank agreement configs and ~0.97 accuracy on `sentences_allagree`.

---

## 6. GPU tier guidance (fine-tuning the core)

The core is BERT-base-class (~110M params, the DistilRoBERTa reference is 82.1M), and Financial PhraseBank is small (≤4,840 rows). Fine-tuning is therefore **cheap and fits comfortably on the smallest training GPU**; the table sizes the realistic options. All numbers assume max sequence 512 (financial headlines are short, so 128–256 is usually enough and faster), mixed precision where available.

| GPU tier | VRAM | Suggested batch / precision | Fit for P21 |
|---|---|---|---|
| **CPU (no GPU)** | system RAM | inference-only; TF-IDF + lexicon baselines + synthetic spine | **The offline default.** The whole pipeline (classify → aggregate → correlate → agent → tests) runs here with no torch required. Transformer *fine-tuning* is impractical on CPU but inference of a small model is fine. |
| **T4** (Colab free) | 16 GB | batch 16–32, fp16 | **More than enough.** BERT-base fine-tune on PhraseBank finishes in minutes; the recommended free-tier target. `requirements_colab.txt` is provisioned for this tier. |
| **L4** | 24 GB | batch 32–64, fp16/bf16 | Comfortable headroom; faster epochs, larger batches. Good default if available. |
| **A100** (40/80 GB) | 40–80 GB | batch 64–128, bf16 | Overkill for this dataset size — useful only for sweeping many configs/seeds or large hyperparameter searches in parallel. |
| **H100** | 80 GB | batch 128+, bf16 | Unnecessary for P21's scale; listed for completeness. The dataset is too small to use this tier meaningfully. |

**Practical recommendation:** a **single T4 (Colab free tier)** is the intended training target — the model is small, the dataset is small, and the task is short-sequence. Anything above L4 buys nothing for P21 except parallel sweeps. The shipped default runnable path needs **no GPU at all**.

---

## 7. Vietnamese — flagged extension (English is the verified default)

The project title references the Vietnamese stock market, so a Vietnamese sentiment path is scoped — but it is an **explicitly flagged extension**, not the measured default, because **no validated Vietnamese *financial*-sentiment model or benchmark exists on the Hub.** The only candidate model (`Boon0710/phoBert-based-financial-news-sentiment-classification`) is an empty auto-card with a `feature-extraction` pipeline, no `id2label`, and no license — unusable.

The VN path is therefore "fine-tune a general PhoBERT backbone yourself":

| HF id | License | Note |
|---|---|---|
| **`vinai/phobert-base`** | **MIT ✅** | The clean, standard Vietnamese backbone to fine-tune — the recommended VN base |
| `vinai/phobert-base-v2` | **AGPL-3.0 ⚠️** | Copyleft / network clause — academic-OK but **product-hostile**; flagged, do not ship in a commercial derivative |
| `wonrax/phobert-base-vietnamese-sentiment` | MIT ✅ | **General** (not finance) sentiment — stopgap reference only |

**Verdict:** English is the verified, measured default of P21. Vietnamese rests on a single unvalidated, unlicensed community dataset plus a self-fine-tuned PhoBERT; the documentation states plainly that **no validated VN financial-sentiment model was found**, and the AGPL-3.0 status of `phobert-base-v2` is flagged so the MIT `phobert-base` is the chosen VN backbone.

---

## 8. Selection summary

| Slot | Choice | License posture |
|---|---|---|
| **Trainable core (default)** | `ProsusAI/finbert`, fine-tuned, fixed `{0:neg,1:neu,2:pos}` head | ⚠️ no HF-card license; Apache-2.0 in upstream GitHub — cite GitHub |
| **Backbone fallback** | `distilbert-base-uncased` (fresh head) | clean general backbone |
| **Clean-license reference / fallback core** | `mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis` | **apache-2.0 ✅ (cleanest)** |
| **Zero-shot references** | `yiyanghkust/finbert-tone` (neutral-first ⚠️), `ahmedrachid/FinancialBERT-…` (unlicensed ⚠️⚠️) | flagged |
| **Classical baselines (proposal-required)** | TF-IDF + `LinearSVC`, TF-IDF + `LogReg`, LM-style finance lexicon, majority(neutral), random | LM dict not on HF — sourced from Notre Dame SRAF ⚠️ |
| **Vietnamese (flagged extension)** | `vinai/phobert-base` (MIT ✅); avoid `phobert-base-v2` (AGPL-3.0 ⚠️) | no validated VN financial model exists |

**The one rule to not get wrong:** remap **every** model's predictions to canonical `{0:neg, 1:neu, 2:pos}` **by label name, never by index** — `ProsusAI/finbert` is positive-first, `yiyanghkust/finbert-tone` is neutral-first, and an index-based map silently corrupts the sentiment index and every correlation downstream.
