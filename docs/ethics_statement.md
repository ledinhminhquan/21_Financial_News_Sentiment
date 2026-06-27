# P21 — Ethics Statement

**Project:** Financial News Sentiment Analysis + Market Correlation (`finsent`)
**Author:** Le Dinh Minh Quan (23127460) · NLP in Industry — Final Assignment (21st / custom project)
**Status:** This document is the ethical centerpiece of P21. It is binding on the code, the API, the dashboard, and the report.

> **The one sentence that governs everything below.** P21 is an **observational, historical, descriptive** tool for studying how the *sentiment of financial news* moves over time and how that sentiment has *co-moved* with a stock-index return series in a fixed historical window. It is **NOT investment advice, NOT a forecast, NOT a price target, NOT a trading signal, and NOT a recommendation to buy, sell, or hold anything.** It emits no auto-action. If you are looking for something to trade on, this is the wrong tool, and using it that way is a misuse the design actively resists.

---

## 1. Observational only — explicitly NOT investment advice (stated first, stated loudest)

P21 does exactly three things, all of them backward-looking:

1. **Classifies** the sentiment of dated financial-news items into `negative / neutral / positive` (canonical order `0=neg · 1=neu · 2=pos`; per-article score `neg=−1 · neu=0 · pos=+1`).
2. **Aggregates** those per-article scores into a daily/weekly **sentiment index** (the mean score per window) and flags **sentiment shifts**.
3. **Correlates** that sentiment index against a **historical stock-index return series** (Pearson r + lead-lag) as a *descriptive* measurement, gated on statistical significance.

None of these steps produce a prediction. The system never says "the market will go up," never says "buy," never ranks securities, never sizes a position, never emits a signal, and never takes an action. The correlation module measures *what already happened* in a fixed historical window; it does not extrapolate forward. This is not a hedge or a disclaimer-of-convenience — it is the actual scope of the system, and the architecture has no component that could produce a forecast even if asked to.

**Where this is enforced and surfaced:**

- A non-advice **disclaimer is attached to every output**: every `POST /analyze` API response carries a `disclaimer` field, and the Gradio dashboard renders the disclaimer prominently and persistently (not hidden behind a tooltip or a collapsed panel).
- The optional LLM "brain" (Anthropic, `claude-haiku-4-5`) is **OFF by default**. When it is enabled at all, it is constrained to an *advisory, neutral, one-sentence gloss* of results already computed; it is contractually forbidden from giving investment advice, naming a direction to trade, or altering the labels, the index, the correlation verdict, or the abstention decisions. The deterministic finite-state machine — not the LLM — owns every decision.
- The product framing, the README, the report, and the dashboard all repeat the observational-only statement. Repetition here is intentional: in a finance context, a single buried disclaimer is an ethical failure.

---

## 2. Correlation is not causation

A measured association between the news-sentiment index and index returns is **descriptive and historical**. It is not evidence that sentiment *causes* returns, and P21 never claims it does.

- **Reverse causality is live.** News frequently *follows* price ("stocks fell today on…"), so an apparent "sentiment → returns" relationship can in fact be "returns → news." The synthetic spine deliberately bakes in a *forward* lead-lag (`return_t = β · sentiment_{t−1} + ε_t`) so the lead-lag machinery can be unit-tested, but on real data the *direction* of any lead-lag is reported as an observation to be interpreted, never as a proven causal arrow.
- **Confounders are the norm.** Macro events (rate decisions, shocks, earnings season) drive *both* news sentiment *and* returns simultaneously, manufacturing correlation with no direct link between the two.
- **Regime dependence and instability.** A correlation estimated on one window can vanish or flip in another. Short windows are especially fragile, and rolling-window correlation is unstable by nature.
- **Spuriousness from the method itself.** Scanning lead-lag over multiple lags (`k ∈ [−max_lag, +max_lag]`) is a multiple-comparison problem; the more lags you test, the easier it is to find a "significant" one by chance.

The dashboard and report state **"correlation is not causation"** prominently alongside any reported r-value, together with the lead-lag caveat, the regime/non-stationarity caveat, and the multiple-comparison caveat. Lead-lag is presented as a *statistical-temporal* observation, never as structural causation.

---

## 3. The danger of overconfident finance models → calibration, abstention, and showing confidence

Overconfidence is uniquely harmful in finance: a confidently wrong sentiment label, presented as certain, invites a real-money decision built on noise. P21 treats calibration and abstention as **core**, not optional features.

- **Calibration is measured, not assumed.** We report **ECE** (Expected Calibration Error) with a reliability diagram, and apply **temperature scaling** as the standard fix. A model that is accurate *but* overconfident is treated as not-yet-fit-for-purpose.
- **Calibrated abstention (agent decision D3).** Articles whose top-class confidence is below `abstain_min_conf = 0.45`, or whose top1−top2 margin is below `abstain_min_margin = 0.10`, are marked **uncertain and excluded from the sentiment index** rather than being silently counted. The system would rather say less than overclaim.
- **Coverage gating (D4).** If too few confident articles survive in a window (`min_index_coverage = 0.4`, `min_articles_per_window = 3`), the index is reported as **low-coverage** instead of being presented as a firm reading.
- **Significance gating (D5).** A correlation is reported **only** if `|r| ≥ min_abs_corr (0.2)` *and* `p < significance_alpha (0.05)` (with enough aligned points); otherwise the system returns **"no reliable / no meaningful correlation."** The verified `β = 0` control series correctly produces *no correlation* — the abstention path is tested, not aspirational.
- **Confidence is shown, never hidden.** Per-article confidence, the uncertain/abstained flag, the index coverage level, and the correlation's r / p / best-lag are all surfaced to the user. Uncertainty is part of the product, not an embarrassment to be smoothed over.

---

## 4. Market-manipulation, herding, and misuse risk → responsible framing

A sentiment-vs-market tool could, if misframed, be misused: to manufacture a false "the news says buy" narrative, to amplify **herding** (everyone reacting to the same sentiment swing), or to dress up a noisy signal as a trading edge. P21's responsible-framing posture:

- **No auto-recommendation, ever.** The system never converts a sentiment reading or a correlation into an actionable "buy/sell/hold." There is no order, no signal, no ranking, no position sizing — and no code path that produces one.
- **Significance gating suppresses the seductive-but-spurious number.** By refusing to report weak or insignificant correlations, the design specifically declines to hand a user a misleading figure they could dress up as alpha.
- **Honest about fragility.** The reported caveats (small-sample fragility, regime breaks, reverse causality, multiple comparisons) are foregrounded precisely so the output cannot be lifted out of context and waved around as a signal.
- **Disclaimer everywhere + human-in-the-loop.** The output is an analytical lens for a human to interpret, not an instruction to act on. The persistent disclaimer and the no-action design keep a human firmly in the loop.

---

## 5. Human-in-the-loop, no auto-recommendation

P21 is decision-support, never a decision-maker. Every output is intended to be **read and interpreted by a person**; the system itself takes no consequential action. The deterministic agent's five decision points are about *whether the data is good enough to report* (ingest, classify, abstain, aggregate/coverage, significance-gate) — never about *what a user should do with their money*. The optional LLM brain, when enabled, is advisory and neutral by contract and cannot override any of those gates. There is no closed loop from a model output to a market action, by design.

---

## 6. Transparency

Trust in a finance tool requires showing the work. P21 exposes, on the dashboard and in the API response:

- **Per-article sentiment labels** with their **calibrated confidence**, plus the **uncertain/abstained** flag for items dropped from the index.
- The **sentiment-index time series**, the **pos/neg/neu ratios**, the **coverage level**, and any detected **shifts** (z-score change-points), with the sentiment-vs-market overlay.
- The **significance test itself** — r, p-value, n, and the best lead-lag — not just a headline number, so a reader can see *why* a correlation was reported or *why* the system abstained.
- The **disclaimer**, attached to every report and shown prominently on the dashboard.
- **Which dataset config** was used (e.g. PhraseBank `sentences_allagree`), so reported metrics are interpretable and reproducible rather than cherry-picked.

The synthetic offline spine (embedded-gold headlines + the `return_t = β · sentiment_{t−1} + ε_t` price series) is documented as such, so no synthetic result is ever mistaken for a real-market finding.

---

## 7. Label subjectivity, class imbalance, and modeling honesty

- **Sentiment labels are subjective.** Financial-news sentiment is an investor-perspective judgment; reasonable annotators disagree. The canonical corpus, **Financial PhraseBank**, ships agreement-stratified configs (`allagree / 75agree / 66agree / 50agree`), and scores are **not comparable across configs** (FinBERT-family models score ~0.97 on `allagree` vs ~0.85 on `50agree`). P21 **reports which config it used** and does not quote a flattering number from the easy config as if it were the hard one.
- **Neutral-heavy imbalance is handled honestly.** Roughly 59% of PhraseBank is neutral, and a "predict neutral always" majority baseline is reported as the floor. The **headline metric is Macro-F1** (with per-class P/R/F1, especially for the rare, decision-relevant **negative** class), *not* raw accuracy, which would flatter the imbalance.
- **Implicit, domain-specific language.** Finance sentiment is often implicit ("missed estimates," "guidance cut," "headwinds"); the lexicon and classifier are built and evaluated against this, and the limitation is acknowledged rather than hidden.

---

## 8. Licensing honesty (datasets and market data)

P21 respects the licenses of everything it touches and **flags every non-commercial or unclear-license asset loudly**. This is an academic deliverable; the offline synthetic spine is the default precisely so the system runs without leaning on restricted data.

**Datasets**

- ⚠️ **Financial PhraseBank (`takala/financial_phrasebank`) — CC-BY-NC-SA-3.0, NON-COMMERCIAL.** Usable for this coursework **with citation**, but **not shippable in a commercial product**, and any redistributed derivative inherits **NC + ShareAlike**. This is the canonical labelled corpus and the single biggest license constraint in the project.
- ⚠️ **NC-by-inheritance derivatives** (`FinanceInc/auditor_sentiment`, `nickmuchi/financial-classification`, FinGPT-derived mirrors, PhraseBank+Twitter bundles tagged Apache): a permissive tag on a bundle that *contains* PhraseBank does **not** override the underlying NC — treat these as NC.
- Cleaner alternatives, flagged accordingly: `zeroshot/twitter-financial-news-sentiment` (MIT — but its Bearish/Bullish label ids are **swapped** vs our order and must be remapped), `TheFinAI/fiqa-sentiment-classification` (MIT, continuous score → binned), `Jean-Baptiste/financial_news_sentiment` (MIT, real news-article text).

**Models**

- ⚠️ Default core **`ProsusAI/finbert`**: Apache-2.0 upstream (GitHub), but **no license on the HF card** — flagged. Cite the upstream LICENSE in docs.
- **Label-order gotcha (an integrity issue, not just a license one):** per-model `id2label` differs — `ProsusAI/finbert` is **positive-first**, `yiyanghkust/finbert-tone` is **neutral-first** — so predictions are mapped **by label name, never by index**. A silent index mismatch would corrupt every downstream sentiment score, index value, and correlation.
- Cleanest-license zero-shot reference: `mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis` (Apache-2.0). Backbone fallback `distilbert-base-uncased`.

**Market-price data**

- ⚠️ **Every real price route is redistribution-restricted:** Yahoo/`yfinance` (personal/research only, redistribution prohibited), Stooq (no redistribution right), FRED S&P (S&P DJI copyrighted, pre-approval required), and **vnstock** for the VN-Index (non-commercial / personal-research only; the vendor itself states "not for trading decisions" — which matches P21's framing exactly).
- Therefore real prices are **pulled at runtime and never committed**; only derived correlation outputs and plots are stored. The **synthetic correlated price series is the offline default**.

**Lexicon**

- ⚠️ The full **Loughran-McDonald** finance dictionary is **not on HF** (Notre Dame SRAF, free academic use, attribution required), so P21 ships a **compact in-repo lexicon** in its place and cites the source.

---

## 9. Vietnamese is a flagged extension, not a verified claim

The project title references the Vietnamese stock market (VN-Index), and a Vietnamese-language path is offered — but **honestly downgraded**. There is **no validated Vietnamese financial-sentiment model or benchmark dataset** on the Hub. The VN path rests on a self-fine-tuned PhoBERT backbone (`vinai/phobert-base`, MIT; note `phobert-base-v2` is **AGPL-3.0** — flagged) and a single new, unlicensed, unvalidated community dataset whose label legend is unconfirmed. **English is the verified, measured default; Vietnamese is an explicitly flagged extension**, and the documentation says so plainly rather than overstating coverage.

---

## 10. Robustness and leakage discipline (ethics in the methodology)

- **Leakage discipline.** Each news item is aligned to the **next tradable return**, and any rolling statistic uses **only past data** — no look-ahead. A tool that secretly peeked at the future would produce impressive, dishonest correlations; P21 forbids this structurally.
- **Stationarity.** Correlation is computed on **returns**, never on raw price *levels* (which are non-stationary and trivially produce spurious correlation).
- **Distribution shift.** Financial language and regimes drift over time; the sentiment-shift detection and the operational monitoring exist partly to surface this, and reported results are framed as window-specific.
- **Short-window fragility.** Significance gating, the n-threshold, and the multiple-comparison caveat collectively guard against celebrating a correlation that a few more data points would erase.

---

## Summary — the ethical contract

P21 is an **observational, transparent, calibrated, license-honest** instrument for studying financial-news sentiment and its *historical* co-movement with market returns. It **explicitly is not** investment advice, a forecast, or a trading signal; it states **correlation is not causation** wherever it reports a correlation; it **abstains** rather than overclaim when confidence or significance is low; it keeps a **human in the loop** and takes **no automated action**; it **shows its confidence, its significance test, and its disclaimer everywhere**; and it **respects and flags** every non-commercial or restricted dataset, model, and market-data license it touches. Anything that would turn this tool into an automated trading signal would violate this statement and the design that backs it.
