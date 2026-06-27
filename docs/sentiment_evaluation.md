# Sentiment & Correlation Evaluation Methodology — P21

**Project:** Financial News Sentiment Analysis + Market Correlation (`finsent`)
**Author:** Le Dinh Minh Quan (23127460) · NLP in Industry — Final Assignment (21st / custom project)
**Canonical label order (load-bearing):** `0 = negative · 1 = neutral · 2 = positive`. Per-article numeric score: `negative = −1 · neutral = 0 · positive = +1`. The aggregated sentiment **index** over a window = the **mean** of those scores.

> **Why this document exists.** P21 has two heads — a 3-class **financial-sentiment classifier** and an **observational, significance-gated market-correlation lens**. Each is evaluated against a different failure mode. The classifier can be *fooled by class imbalance* (neutral dominates) and *dangerously overconfident* (finance). The correlation lens can *hallucinate a signal* from noise (multiple-comparison + small-sample fragility). This doc defines exactly how each is measured, what every baseline isolates, and how the offline synthetic spine lets us prove — against a *known answer* — that the system recovers a real signal **and** abstains on a fake one. Throughout, the framing is **observational, NOT investment advice or prediction**, and **correlation ≠ causation**.

---

## 1. Scope: what is measured vs. what is deterministic

Exactly **one component is trained and "measured"** in the statistical sense — the financial-sentiment **classifier**. Aggregation (`per-article → daily/weekly index`), shift detection, and market correlation are **deterministic algorithms**, not learned models. This separation is the whole point of the synthetic spine: because aggregation/correlation are fixed code, we can bake a *known* signal into synthetic data and assert the code recovers it — the classifier is the only thing whose accuracy is in question.

Two evaluation tracks therefore run independently and then jointly through the agent:

| Track | What it scores | Primary question |
|---|---|---|
| **A — Classification** | per-article sentiment vs. gold label | Does the model get the *headline* right despite neutral-heavy imbalance, and is its confidence *calibrated*? |
| **B — Correlation** | aggregated sentiment index vs. market returns | Does the agent **recover a real lead-lag** when one exists, and **abstain** when one does not (the false-positive guard)? |

---

## 2. Track A — Classification metrics (3-class, neutral-heavy imbalance)

The label distribution is **neutral-heavy** (~59% neutral in Financial PhraseBank `sentences_allagree`). Accuracy alone is misleading here: a "always neutral" classifier scores ~0.59 accuracy while being useless on the decision-relevant **negative** class. We therefore lead on **Macro-F1**.

### 2.1 Accuracy

`Accuracy = (correct predictions) / (total predictions)`. Reported as a **secondary, headline-comparable** number only. It is dominated by the majority (neutral) class and **must never be reported alone** for this task.

### 2.2 Macro-F1 (PRIMARY headline metric)

For each class `c ∈ {neg, neu, pos}`:

```
Precision_c = TP_c / (TP_c + FP_c)
Recall_c    = TP_c / (TP_c + FN_c)
F1_c        = 2 · Precision_c · Recall_c / (Precision_c + Recall_c)
```

`Macro-F1 = mean(F1_neg, F1_neu, F1_pos)` — the **unweighted** average across the three classes. Because it weights each class equally regardless of support, it does **not** let the dominant neutral class mask poor performance on the rare-but-important **negative** class. This is the number the project headlines.

### 2.3 Per-class P/R/F1 (required)

The per-class breakdown `{Precision_c, Recall_c, F1_c}` for neg/neu/pos is **required**, not optional. Negatives are the rarest and most decision-relevant slice (a missed-estimate / guidance-cut headline matters more than another neutral filing). Per-class recall on **negative** is the metric a reader of this system should care about most.

### 2.4 Weighted-F1 (secondary)

`Weighted-F1 = Σ_c (support_c / N) · F1_c` — the support-weighted average. Reported as a **secondary** number for comparability with literature that quotes it; it tracks accuracy more closely than Macro-F1 and so partially re-inherits the imbalance bias. Use it for cross-paper comparison, not for model selection.

### 2.5 Confusion matrix

The full 3×3 confusion matrix (rows = gold, columns = predicted). The **diagnostic story** lives in the off-diagonal **neu↔pos** and **neu↔neg** cells — finance models characteristically smear mild positives/negatives into neutral and vice-versa. Hard neg↔pos confusions (a sign flip) are the most damaging and should be near-zero.

### 2.6 ECE — Expected Calibration Error (calibration; centerpiece)

**Overconfidence in finance is dangerous**, so calibration is a first-class metric here, not an afterthought. ECE measures the gap between a model's **confidence** (its top predicted probability) and its **actual accuracy** at that confidence level.

**Binning + formula.** Partition the [0, 1] confidence range into `M` equal-width bins `B_1 … B_M` (the repo uses `M = 10`, i.e. [0.0,0.1), [0.1,0.2), … [0.9,1.0]). Assign each prediction to the bin of its top probability. For each bin `B_m`:

```
acc(B_m)  = (1/|B_m|) · Σ_{i∈B_m} 1[ ŷ_i = y_i ]        # empirical accuracy in the bin
conf(B_m) = (1/|B_m|) · Σ_{i∈B_m} p̂_i                    # mean top-probability in the bin
```

Then

```
ECE = Σ_{m=1..M} (|B_m| / n) · | acc(B_m) − conf(B_m) |
```

i.e. the **support-weighted mean absolute gap** between accuracy and confidence across bins. ECE = 0 means perfectly calibrated; a positive ECE driven by `conf > acc` indicates **overconfidence** (the dangerous direction in finance). Grounded in Guo et al. 2017 (*On Calibration of Modern Neural Networks*, arXiv:1706.04599). The companion **reliability diagram** plots `acc(B_m)` vs `conf(B_m)`; the standard fix is **temperature scaling** (a single scalar `T` on the logits, fit on a held-out split). Optional companions: **MCE** (max bin gap) and **Brier score**.

### 2.7 Abstention / coverage metrics (the agentic value-add)

Because the agent **abstains** on low-confidence articles (D3), we report the abstention trade-off explicitly:

- **Coverage** = fraction of articles *kept* (above the abstain thresholds).
- **Accuracy-on-accepted** (selective accuracy) = accuracy computed only over kept articles.
- **Abstention rate** = `1 − coverage` at the chosen threshold.
- **Risk–coverage curve** = selective error plotted against coverage as the confidence threshold sweeps from 0→1. A well-calibrated model's risk *drops* monotonically as coverage shrinks; that monotonic drop is the evidence that abstention is buying real reliability rather than just discarding hard cases at random.

See §6 for the tuning sweep that picks the operating point.

---

## 3. Track A — Baselines and what each isolates

The proposal explicitly requires a **classical TF-IDF comparison**. The baseline ladder isolates one source of difficulty at each rung. Expected ordering:

```
random  <  majority  <  finance lexicon  ≈  TF-IDF+linear  <  zero-shot FinBERT  <  fine-tuned FinBERT (core)
```

| Baseline | What it is | What it **isolates** / proves |
|---|---|---|
| **Random** | uniform random over {neg, neu, pos} | The absolute floor; sanity-checks the harness wiring and label decoding. |
| **Majority** | always predict **neutral** (class 1) | The **imbalance floor**. Shows exactly how much "accuracy" is free from the ~59% neutral prior — and exposes that its Macro-F1 is poor (F1_neg = F1_pos = 0). This is *why* accuracy alone is banned. |
| **Finance lexicon** (Loughran-McDonald style) | count domain pos/neg terms; sign of net count → label | Isolates **how far pure domain vocabulary gets you** with zero learning. The full LM dictionary is **NOT on HF** (Notre Dame SRAF, sraf.nd.edu — free academic use, attribution required), so a **compact in-repo lexicon** is used. This same lexicon is the offline stub classifier and the engine behind the synthetic generator's embedded gold labels. |
| **TF-IDF + LinearSVC / LogReg** | scikit-learn linear model over TF-IDF features | The **required classical comparison**. Isolates **what shallow lexical features + a linear boundary** achieve without contextual embeddings. **LogReg** additionally gives near-calibrated probabilities → a clean ECE comparison point against the neural model; **LinearSVC** is usually the stronger classifier. This is also the fully-offline production core. |
| **Zero-shot FinBERT** | `ProsusAI/finbert` etc., no fine-tuning | Isolates the value of **pretrained financial-domain knowledge alone**, before task fine-tuning. Requires the per-model id2label remap (§5). |
| **Fine-tuned FinBERT (core)** | the measured trainable system | The system under test; should **beat every rung above**. |

Each rung answers a specific question — *"is the gain coming from the prior, from domain vocabulary, from lexical features, from pretrained embeddings, or from fine-tuning?"* — rather than reporting a single opaque number.

---

## 4. Track B — Market-correlation evaluation

The enhancement correlates the **aggregated sentiment index** with a **stock-index return series** as an **observational/historical** analysis (the title references the Vietnamese market / VN-Index). This is **explicitly NOT prediction or investment advice**, and **correlation is not causation** — both stated on every report and the dashboard.

### 4.1 Definitions

- **Returns, not levels.** Correlate **returns** `r_t` (the synthetic generator emits returns directly; for real series, log-returns `r_t = ln(P_t / P_{t−1})`) against the sentiment index. Raw price *levels* are non-stationary and produce **spurious** correlations — never used.
- **Pearson r.** `r = cov(X, Y) / (σ_X · σ_Y)` over the aligned `(sentiment_index_t, return_t)` pairs, `r ∈ [−1, 1]`.
- **p-value.** Computed from the t-approximation `t = r · sqrt((n − 2) / (1 − r²))` against a t-distribution with `n − 2` degrees of freedom, implemented in **numpy only (no scipy)**. Reported always with **n** (number of aligned points).
- **Lead-lag cross-correlation.** `corr(sentiment_{t−k}, return_t)` evaluated for each lag `k ∈ [−max_lag, +max_lag]` with `max_lag = 5`. Report the lag of **peak |r|**. **`k > 0` ⇒ sentiment LEADS returns** (the interesting case); `k < 0` ⇒ returns lead sentiment (reverse causality / news-follows-price); `k = 0` ⇒ contemporaneous.

### 4.2 The synthetic ground truth (why we can actually grade this)

The offline generator (`data/synth_news.py`) bakes in a **known, recoverable** answer. A smooth latent daily "market mood" drives both (1) each day's headline sentiment-label distribution and (2) — *with a lag* — the return series:

```
return_t = β · sentiment_index_{t − lag} + ε_t ,   ε ~ N(0, σ²)
```

So the daily aggregated sentiment index **genuinely LEADS** the price by `lag` days, with a sign set by `β`. The evaluation asserts the agent:

1. **Detects the real correlation** — `|r|` clears the gate and `p < α`.
2. **Recovers the lead-lag** — the peak-|r| lag matches the baked-in `lag` (k > 0, sentiment leads).
3. **Recovers the sign** — `sign(r) = sign(β)`.

### 4.3 The β = 0 CONTROL — the false-positive guard

A second synthetic series sets **β = 0**: the return series is pure noise with **no link** to sentiment. The evaluation asserts the agent **reports `no_correlation`** on this series — it does **not** hallucinate a signal. This is the single most important correlation test in the project: a system that "finds" a correlation in pure noise is worse than useless in finance. The control passing = the abstention machinery (significance gating) actually works.

### 4.4 Significance gating (the abstention hook for Track B)

The agent reports a correlation **only if** it clears all gates (D5); otherwise it returns **"no meaningful correlation"**:

```
report a correlation  ⇔  |r| ≥ min_abs_corr (0.2)  AND  p < significance_alpha (0.05)  AND  n ≥ ~30 aligned points
```

`require_significant_corr = True` by default. The gate is what makes the β = 0 control abstain and what protects against short-window flukes.

---

## 5. The id2label gotcha (load-bearing for both tracks)

Per-model `id2label` orderings **differ**, and a wrong remap silently corrupts *every* prediction (and therefore every downstream index value and correlation). **Map predictions by LABEL NAME, never by index.**

- `ProsusAI/finbert` (default core) is **POSITIVE-first**: `{0:positive, 1:negative, 2:neutral}` → remap to canonical `{neg:0, neu:1, pos:2}`.
- `yiyanghkust/finbert-tone` is **NEUTRAL-first**: `{0:Neutral, 1:Positive, 2:Negative}` → remap.
- `mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis` is **already canonical** `{0:neg, 1:neu, 2:pos}` (and Apache-2.0 — the cleanest license).
- `zeroshot/twitter-financial-news-sentiment` has Bearish/Bullish ids **swapped** vs ours → remap (0↔neg, 1↔pos, 2↔neu).

The fine-tuned core is trained to a **fixed head `{0:neg, 1:neu, 2:pos}`** so every reference remaps to one order.

---

## 6. Abstention ↔ coverage trade-off (the tuning sweep)

Abstention (D3) drops articles below `abstain_min_conf = 0.45` **or** with top1−top2 `margin < 0.10` from the index. Aggressive abstention raises selective accuracy but shrinks coverage — and if coverage falls below the index gate (`min_index_coverage = 0.4`, `min_articles_per_window = 3`), whole windows of the sentiment index go dark, which then starves Track B of aligned points.

The **tune sweep** therefore searches the confidence/margin thresholds to balance:

- **selective accuracy** (want high) vs **coverage** (want ≥ the index gate),
- reported as a **risk–coverage curve** with the chosen operating point marked.

The picked point must leave enough confident articles per window to keep `min_index_coverage` satisfied — abstention must not be so aggressive that it breaks the correlation track. This couples the two tracks: the right abstention threshold is the one that maximizes selective accuracy **subject to** keeping the index (and thus the correlation) measurable.

---

## 7. Synthetic-offline vs. real (PhraseBank) story

The project runs two regimes, and the docs are explicit about which numbers come from which:

- **Offline synthetic (the locked default; `use_hf=False`, `price_source="synthetic"`).** No torch, no network. The **lexicon/stub classifier** over **embedded-gold synthetic headlines** plus the **synthetic correlated price series**. This is the CI/test path and the source of the verified numbers in §8. Because the gold label is *embedded by construction* and the lead-lag is *baked in by construction*, both tracks are graded against a **known answer** — the synthetic regime tests the *machinery*, not the SOTA-ness of the model.
- **Real (`takala/financial_phrasebank`, config `sentences_allagree`).** The canonical labelled corpus — high inter-annotator agreement, labels `0=neg/1=neu/2=pos`, ~59% neutral. Headline on `sentences_allagree`; also report `75agree` for literature comparability (FinBERT scores differ markedly across configs — `~0.97–0.98` acc on `allagree` vs `~0.85–0.88` on `50agree`, so **always state the config**). **⚠️ LICENSE: CC-BY-NC-SA-3.0 — NON-COMMERCIAL.** Usable for this coursework **with citation**, **NOT shippable commercially**; any redistributed derivative inherits NC + ShareAlike. **Flagged loudly.** The clean MIT substitutes for a commercial-clean run are `zeroshot/twitter-financial-news-sentiment`, `TheFinAI/fiqa-sentiment-classification`, and `Jean-Baptiste/financial_news_sentiment`.

The synthetic regime answers *"does the system work end-to-end and recover known answers?"*; the PhraseBank regime answers *"how good is the classifier on real, human-labelled finance text?"*. They are reported separately and never conflated.

---

## 8. Metrics table + verified offline numbers

**Classification (Track A):**

| Metric | Definition | Role | Verified offline (lexicon + synthetic) |
|---|---|---|---|
| Accuracy | correct / total | secondary; never alone | **~0.93** |
| **Macro-F1** | mean of per-class F1 | **PRIMARY (headline)** | **~0.93** |
| Per-class P/R/F1 | per neg/neu/pos | required (neg most important) | reported per class |
| Weighted-F1 | support-weighted F1 | secondary (literature compare) | reported |
| Confusion matrix | 3×3 gold×pred | diagnostic (neu↔pos, neu↔neg) | reported |
| ECE | `Σ (|B_m|/n)·|acc−conf|`, M=10 bins | calibration (overconfidence = dangerous) | reported + reliability diagram |
| Coverage / selective acc / abstention rate | see §2.7 | abstention value-add | risk–coverage curve |

**Correlation (Track B):**

| Metric | Definition | Role | Verified offline (synthetic) |
|---|---|---|---|
| Pearson r | `cov/(σ_X σ_Y)` over returns vs index | strength of association | **r ~ 0.44** (real-signal series) |
| p-value | numpy t-approximation, with n | significance gate | `< α (0.05)` on real-signal series |
| Best lead-lag | peak-\|r\| lag over `k∈[−5,+5]` | does sentiment LEAD returns? | **sentiment leads returns ~2 days** (recovered) |
| β = 0 control verdict | gate on the no-link series | **false-positive guard** | **`no_correlation`** (correctly abstains) |

**End-to-end agent (the 5 decision points, D1–D5):** verified offline that **all 5 decisions fire**, the agent **RECOVERS the baked-in lead-lag** (sentiment leads returns ~2 days, r ~ 0.44), and the **β = 0 control reports `no_correlation`** (no hallucinated signal). The agent value-add measured here = *detects-the-real-correlation* + *recovers-the-lead-lag* + *control-correctly-abstains*.

> **Read these numbers correctly.** acc/Macro-F1 ~0.93 are on the **offline synthetic, lexicon-classifier** path where the gold label is *embedded by construction* — they validate the **harness and the recoverability of the signal**, not a real-world SOTA claim. Real-corpus FinBERT numbers (PhraseBank, with the config stated) are reported separately and are the figures to cite for model quality.

---

## 9. On the unreliability of correlation as evidence

The market-correlation lens is the most **abusable** part of the system, so its evaluation is deliberately conservative.

- **Significance gating is mandatory.** A correlation is reported **only** when `|r| ≥ 0.2`, `p < 0.05`, and `n ≥ ~30` aligned points. Below any threshold the agent says **"no meaningful correlation"** rather than printing a seductive but meaningless number. The **β = 0 control** (§4.3) is the standing proof that this gate works.
- **Multiple-comparison caution.** Scanning **11 lags** (`k ∈ [−5, +5]`) and picking the peak inflates the family-wise false-positive rate — the more lags you test, the more likely one clears `p < 0.05` by chance. The methodology **flags this Bonferroni-style multiple-comparison risk explicitly** and treats a lone significant lag among eleven with suspicion; a recovered signal is credible when it is *consistent* (right lag, right sign, clears the gate) as on the synthetic real-signal series, not when it is a single lucky lag.
- **Small-sample & regime fragility.** Short windows make `r` unstable; non-stationarity and regime breaks can manufacture or destroy apparent correlation. Hence returns-not-levels, an `n` floor, and disclosure of these limits on the dashboard.
- **Correlation ≠ causation.** Even a clean, significant, leading correlation is a **statistical temporal observation**, never structural causation. Reverse causality (news-follows-price) and confounders (a macro event driving *both* sentiment and returns) are acknowledged. **Leakage discipline:** each news item is aligned to the *next* tradable return and only past data feeds any rolling statistic.
- **No auto-recommendation; LLM brain off.** The optional Anthropic "brain" is **OFF by default**; when on it only adds an advisory one-sentence neutral gloss and **never** gives investment advice or changes the labels / index / verdict.

The system is built to **abstain loudly** rather than over-claim — that posture is itself the evaluation criterion for Track B.

---

## 10. Licensing flags affecting evaluation (must respect)

- **`takala/financial_phrasebank` — CC-BY-NC-SA-3.0 NON-COMMERCIAL ⚠️** — the canonical eval corpus; coursework-with-citation only, not shippable, derivatives inherit NC + ShareAlike.
- **`ProsusAI/finbert` — no license on its HF card ⚠️** (Apache-2.0 only on the upstream GitHub LICENSE — cite that, not the silent card).
- **NC-by-inheritance derivatives** (`FinanceInc/auditor_sentiment`, `nickmuchi/financial-classification`, FinGPT mirrors) ⚠️ — convenience only; NC carries through.
- **Real market-price routes** (Yahoo/yfinance, Stooq, FRED-S&P, **vnstock** for VN-Index) are **all redistribution-restricted ⚠️** — pulled at runtime, never committed; the **synthetic price series is the offline default**, and only derived correlation outputs/plots are stored.
- **Vietnamese is a FLAGGED EXTENSION ⚠️** — no validated VN *financial*-sentiment model or benchmark exists on the Hub; the VN path rests on a single unvalidated, unlicensed community dataset + a self-fine-tuned PhoBERT (`vinai/phobert-base` MIT ✅; `phobert-base-v2` AGPL-3.0 ⚠️). **English is the verified, measured default.**

---

*All offline numbers are reproducible from the locked synthetic spine (`seed=42`) with `use_hf=False`, `price_source="synthetic"`. Real-corpus numbers must always state the PhraseBank config used. This system is observational and is NOT investment advice, a forecast, or a trading signal.*
