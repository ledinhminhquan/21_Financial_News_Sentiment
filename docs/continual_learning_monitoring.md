# P21 — Continual Learning & Monitoring

**Author:** Le Dinh Minh Quan (23127460) · **Course:** NLP in Industry — Final Assignment (21st / custom project)
**Package:** `finsent` · **Scope of this doc:** how the deployed Financial-News-Sentiment + Market-Correlation system is *kept honest over time* — what we log, how we detect drift in both the language and the market regime, how analyst feedback re-enters training, and how/when we re-fine-tune the classifier and re-run the significance gate.

> **One-line thesis.** A sentiment classifier *and* a sentiment→return correlation both decay, but for **different reasons and on different clocks**: the classifier drifts because **financial language changes** (new tickers, new themes, new euphemisms); the correlation drifts because the **market regime changes** (the relationship is non-stationary). Monitoring P21 means watching *both* clocks, and **never assuming a once-significant correlation is still significant**.

---

## 1. Why P21 needs continual learning at all

Three of P21's components are deterministic algorithms (aggregation, shift detection, the Pearson/lead-lag math) and do **not** drift in themselves — given the same inputs they return the same outputs. The two things that *do* decay are:

1. **The trainable core** — the fine-tuned FinBERT-family classifier (`ProsusAI/finbert`, fixed head `{0:neg, 1:neu, 2:pos}`). Its inputs are real financial-news headlines whose vocabulary, named entities, and sentiment idioms shift over months. This is **covariate/label drift on the classifier**.
2. **The sentiment→return relationship** — the empirical correlation between the aggregated sentiment index and the stock-index return series. This relationship is **non-stationary by nature**: the `β` and the best lead-lag that the agent recovers today can shrink to zero, flip sign, or move to a different lag after a regime change (rate-hike cycle, crisis, sector rotation). This is **concept drift on the correlation**.

These two failure modes are independent. The classifier can stay perfectly calibrated while the correlation evaporates, and the correlation can stay strong while the classifier rots on new tickers. **P21 monitors and remediates them separately.** This separation is exactly why the offline synthetic spine isolates the classifier as the only *learned* component: it lets us attribute a metric regression to the right cause.

---

## 2. What we log: the monitoring surface (`monitoring/drift_report.py`)

Every agent run (whether triggered by the FastAPI `POST /analyze`, the Gradio dashboard, or a batch job) emits a **structured JSONL job-log record**. `monitoring/drift_report.py` is the consumer: it reads the accumulated job logs and rolls them up into a drift report. Reuses the P12 drift-monitoring scaffolding (logging schema, rolling-window comparison, reference-vs-current windows) adapted to P21's signals.

### 2.1 Per-run fields written to the job log

Each `/analyze` call (one dated-news batch, optionally with prices) appends one record:

| Field | Source (agent decision point) | Why it is monitored |
|---|---|---|
| `ts`, `batch_id`, `n_articles` | ingest (D1) | volume baseline; sudden volume change is itself a signal |
| `n_valid`, `n_rejected_ingest` | D1 | input quality; rising rejects ⇒ upstream feed problem |
| `abstain_rate` | calibrated abstention (D3) | **headline health metric** — fraction of articles dropped below `abstain_min_conf=0.45` / margin `<0.10` |
| `mean_confidence`, `mean_margin` | D2/D3 | distribution of classifier confidence; a downward drift precedes accuracy loss |
| `label_dist` (neg/neu/pos fractions) | D2 | prior shift; a sudden swing from the ~59%-neutral PhraseBank-like prior is a drift flag |
| `mean_sentiment_index` | aggregate (D4) | the daily/weekly index mean for the batch window |
| `index_coverage` | D4 | fraction of windows clearing `min_articles_per_window=3`; low coverage ⇒ index is thin |
| `n_shifts`, `shift_dates` | D4 (z-score, `shift_zscore=1.5`) | **shift frequency** — how often the sentiment index breaks its rolling band |
| `corr_r`, `corr_p`, `corr_n`, `best_lag` | market-correlate (D5) | **mean correlation r**, its p-value, aligned-sample size, recovered lead-lag |
| `corr_verdict` | D5 gate | `significant` vs `no_meaningful_correlation` (gate: `|r|>=0.2` AND `p<0.05` AND `n` adequate) |
| `latency_ms` (total + per-stage) | wrapper | classify/aggregate/correlate latency; CPU-offline budget tracking |
| `model_version`, `lexicon_version`, `config_hash` | registry | ties every metric to the exact artifact that produced it |

### 2.2 What `drift_report.py` computes from the rolled-up logs

The report aggregates the per-run records over a rolling window and compares a **current window** against a **reference window** (the period right after the last accepted re-fine-tune). Tracked aggregates:

- **Abstain rate** — mean and trend. A **rising abstain rate is the single earliest classifier-drift signal**: when new tickers/themes appear, the classifier's top-prob and top1−top2 margin fall, more articles fail D3, and they get excluded from the index. A creeping abstain rate means the model is increasingly *unsure*, usually before it is *wrong*.
- **Mean sentiment index** and its variance — detects a persistent level shift (the market mood baseline moving) vs. transient spikes.
- **Shift frequency** — shifts-per-window. A jump in shift frequency can mean either a genuinely turbulent market *or* a destabilized classifier producing noisier per-article scores. Cross-check against abstain rate to disambiguate: turbulence raises shifts but not necessarily abstention; classifier rot raises both.
- **Mean correlation r** (and the distribution of `corr_verdict`) — the **headline market-regime metric**. A falling `mean |r|`, a rising fraction of `no_meaningful_correlation` verdicts, or a **migrating `best_lag`** all indicate the sentiment→return relationship is changing. (See §4 — this is the one that quietly invalidates the whole correlation story.)
- **Latency** — p50/p95 per stage, to catch a regressed model or a slow real-price pull breaking the CPU/offline budget.
- **Label-distribution divergence** — a simple PSI / KL between the current label mix and the reference mix; a large divergence flags prior shift even when accuracy labels are unavailable.

The report is **descriptive and threshold-flagged, not auto-acting**: it raises ⚠️ flags and proposes actions (re-estimate correlation, schedule re-fine-tune, inspect feed) but **never silently retrains or changes a verdict** — consistent with P21's no-auto-action ethics stance.

---

## 3. Financial-language drift → re-train the classifier

The classifier was fine-tuned on Financial PhraseBank (`takala/financial_phrasebank`, `sentences_allagree`, **CC-BY-NC-SA-3.0 — non-commercial ⚠️**). That corpus is a fixed snapshot of mid-2010s analyst-style language. Live news drifts away from it:

- **New tickers / entities** — companies IPO, rename, or merge; tickers the model never saw arrive in headlines. The model has no learned association for them and leans on surrounding tone, which is weaker.
- **New themes / vocabulary** — "AI capex", "rate pivot", "tariff overhang", new crisis jargon. PhraseBank predates them; the lexicon baseline (compact in-repo Loughran-McDonald-style dictionary) misses them entirely.
- **Shifting idioms of implicit sentiment** — the synthetic spine deliberately bakes in *implicit* cues ("missed estimates", "guidance cut", "headwinds"), but real implicit sentiment evolves. What reads as bearish this year may be priced-in boilerplate next year.

### 3.1 How drift surfaces in the monitoring signals

Because we usually **do not have ground-truth labels on live news**, language drift is detected through **unlabeled proxies** first:

1. **Rising abstain rate** (the leading indicator) — new vocabulary lowers confidence/margin → more D3 abstentions.
2. **Confidence distribution shift** — `mean_confidence`/`mean_margin` drift down even where the article *is* classified.
3. **Label-distribution / embedding divergence** — PSI/KL on the output label mix; optionally an embedding-distance check of incoming text against the training distribution (reused P12 drift idea).

When these proxies cross their flags **and** a labeled audit (§5) confirms a Macro-F1 / per-class-F1 regression on a fresh sample, the classifier is scheduled for **periodic re-fine-tuning** (§6). The negative class is the priority: negatives are rare and most decision-relevant, so a per-class recall drop on `neg` is treated as more urgent than an equivalent drop on `neu`.

---

## 4. Market-regime drift → re-estimate the correlation (NEVER assume it is fixed)

**This is the most important section of this document.** The sentiment→return relationship is **non-stationary**. The agent's D5 gate today might report `r ≈ 0.44`, sentiment leading returns by ~2 days, `p < 0.05` — but that number is a property of *the current regime*, not a law.

### 4.1 A once-significant correlation can vanish — and the gate must re-run

Regime changes (monetary-policy turns, liquidity crises, a shift in who is trading on news vs. flow) can:

- **shrink `|r|` below `min_abs_corr=0.2`** → the relationship is no longer materially strong;
- **push `p` above `significance_alpha=0.05`** → it is no longer statistically distinguishable from noise;
- **move the best lead-lag** to a different `k` (or to `k<=0`, i.e. returns now *lead* sentiment — reverse causality / news-follows-price);
- **flip the sign of `r`** entirely.

Therefore P21's design rule is explicit: **the significance gate is not computed once and cached — it is re-run on every fresh window.** The D5 gate (`require_significant_corr=True`, `|r|>=0.2`, `p<0.05`, adequate `n`, lags `k∈[−5,+5]`) is re-evaluated each analysis, and the monitoring layer additionally tracks the **rolling correlation over time** so a *decaying-but-still-passing* correlation is visible before it actually fails the gate. When the rolling `|r|` trends toward the threshold, or `best_lag` starts migrating, the report flags **"correlation regime change — re-estimate, do not trust the historical r."**

Operationally:

- **Never persist a "the correlation is X" conclusion as a constant.** The dashboard and `/analyze` response always show the correlation *for the analyzed window*, dated, with `n`, `p`, and the disclaimer that it is observational and regime-dependent.
- **Periodically re-estimate** `β`/`r`/best-lag on a moving window rather than assuming the fine-tune-time relationship holds. This is cheap (it is just NumPy Pearson + the t-approximation p-value + the lead-lag cross-correlation; no scipy, no retraining) and so can run on every batch and on a schedule.
- **Multiple-comparison discipline carries over.** Re-running the gate across 11 lags each window means the Bonferroni/multiple-comparison caveat applies every time, not just at launch — a spuriously "significant" lag is *more* likely to appear precisely when the true signal has decayed.
- **The `β=0` control stays in the test suite.** The offline synthetic spine keeps a `β=0` series asserting the agent reports `no_correlation`. Any monitoring or re-estimation change is validated against it so the gate can never start hallucinating a signal where there is none.

The clean separation matters: **a regime change does not mean the classifier is broken.** If `mean correlation r` collapses while abstain rate, confidence, and label distribution are stable, the correct action is **re-estimate the correlation and report "no reliable signal"** — *not* to retrain the classifier. Conversely, classifier rot can *masquerade* as correlation decay by injecting noise into the index, which is why the monitoring report cross-reads the classifier-health signals before attributing a correlation drop to the market.

---

## 5. Feedback capture: analyst corrections as new training data

P21 is observational and emits no auto-action, but a human analyst reviewing the dashboard *is* in the loop, and their corrections are the cheapest source of fresh, in-domain labels.

- **What is captured.** When an analyst marks a per-article label as wrong (e.g. the model called a "guidance reaffirmed" headline `neg`, analyst corrects to `neu`), the system logs the article text, the model's predicted label + confidence + margin, the **corrected gold label**, the analyst id, and a timestamp. Abstained articles that an analyst chooses to label are *especially* valuable — they are exactly the low-confidence region the model is weakest on.
- **Where it goes.** Corrections are appended to a **feedback store** (versioned, never mixed silently into the canonical PhraseBank split). Each record keeps provenance so a future audit can trace any training example back to who labeled it and when.
- **Class-balance care.** Because negatives are rare and most decision-relevant, the capture UI is biased toward surfacing likely-negative and high-disagreement items for review, so feedback does not just reinforce the neutral majority.
- **Licensing hygiene.** Analyst-corrected **real news text** the institution owns or licenses is clean to train on; it must **not** be commingled with the **NC-licensed PhraseBank** in any redistributed artifact (ShareAlike + NC inherit). The feedback store is kept as a separate, separately-licensed shard, and any released model card states which shards trained it.
- **Quality gate before it becomes training data.** Feedback is treated as *candidate* labels: an inter-annotator / second-review check (echoing PhraseBank's own agreement-level configs) filters noisy corrections before they enter a fine-tune set, so a single mistaken analyst click cannot poison the model.

---

## 6. Periodic re-fine-tuning of the classifier

Re-fine-tuning reuses the **P11 calibration/ECE + abstention training harness** and the standard `training/` recipe — same fixed head `{0:neg, 1:neu, 2:pos}`, same per-model `id2label` remap-by-name discipline (`ProsusAI/finbert` is positive-first; **always map by label name, never by index**).

**Trigger conditions (any one, AND-gated by a labeled-audit confirmation):**

- abstain rate / confidence drift flagged by `drift_report.py` over a sustained window, **and** a fresh labeled audit sample shows a Macro-F1 or per-class (esp. `neg`) F1 regression beyond tolerance;
- enough accumulated, quality-gated analyst feedback to materially shift the training distribution;
- a scheduled cadence (e.g. quarterly) as a floor, so the model never silently ages even if no single flag fires.

**Recipe (unchanged from the locked design, plus the new data):**

1. Assemble the fine-tune set = canonical PhraseBank config (report which: `sentences_allagree` headline, `75agree` for comparability) **+** the quality-gated analyst-feedback shard, kept license-separated.
2. Fine-tune the FinBERT-family core; keep the TF-IDF+LinearSVC/LogReg, majority-`neutral`, finance-lexicon, and random baselines as the regression floor — a re-fine-tune that does not beat them is rejected.
3. **Re-calibrate** (temperature scaling) and recompute **ECE** — overconfidence in finance is dangerous, so a new model that is more accurate but less calibrated is *not* automatically accepted. The abstention thresholds (`abstain_min_conf=0.45`, margin `0.10`) are re-validated against the new calibration.
4. **Promotion gate.** The candidate is registered with a new `model_version` and shadow-evaluated against the live model on a held-out + recent-feedback set. It is promoted **only if** Macro-F1 (primary), per-class `neg` recall, **and** ECE all hold or improve. No silent overwrite; the registry keeps the prior version for rollback.
5. **Re-baseline monitoring.** On promotion, the `drift_report.py` reference window is reset to the post-promotion period so subsequent drift is measured against the *new* model, not the old one.

Crucially, **re-fine-tuning the classifier does NOT re-validate the correlation** — that is a separate clock (§4). After any model promotion, the market-correlation gate is re-run from scratch on a fresh window, because a new classifier produces a (slightly) different sentiment index and the historical `r`/`best_lag` no longer apply to it.

---

## 7. Reuse of P12 drift ideas (and what is new for P21)

**Reused from P12 (Drift Monitoring):**
- the job-log → rolling-window → reference-vs-current comparison scaffolding;
- distribution-divergence checks (PSI/KL on label mix, optional embedding distance) as **unlabeled** drift proxies;
- the operational-monitoring report format and threshold-flagging (flag, don't auto-act);
- the change-point / z-score machinery, here pointed at the **sentiment index** for shift detection (`shift_zscore=1.5`).

**New for P21's monitoring:**
- **abstain rate as the primary leading indicator** of classifier language-drift (from the P11 calibrated-abstention head);
- **rolling correlation + lead-lag stability tracking** — monitoring a *relationship* (sentiment↔return), not just an input distribution, and treating its **significance gate as something that must re-run every window**;
- the **`β=0` synthetic control** wired into CI so the abstention/no-correlation behavior is regression-tested continuously;
- explicit **two-clock attribution** (language drift → retrain classifier; regime drift → re-estimate correlation) so a metric regression is routed to the right remediation.

---

## 8. Operating checklist

- [ ] Every `/analyze` run appends a full job-log record (abstain rate, mean index, shift count, `r`/`p`/`n`/`best_lag`, verdict, per-stage latency, artifact versions).
- [ ] `monitoring/drift_report.py` runs on a schedule, rolls up the logs, and flags: rising abstain rate, confidence/label-distribution drift, shift-frequency jumps, decaying or sign-flipping correlation, migrating best-lag, latency regressions.
- [ ] The D5 significance gate is **re-computed every window** and the rolling `|r|` is tracked; a once-significant correlation that decays is flagged **before** it silently fails the gate — and the dashboard never presents a cached "the correlation is X".
- [ ] Analyst label corrections are captured with provenance, quality-gated, and kept in a **license-separated** feedback shard (no NC PhraseBank commingling in released artifacts).
- [ ] Re-fine-tuning is triggered by sustained unlabeled-drift flags **confirmed by a labeled audit**, or by accumulated feedback, or a scheduled floor — and is promoted only if Macro-F1, `neg` recall, **and** ECE all hold/improve, with rollback retained.
- [ ] After any model promotion, the correlation gate is **re-estimated from scratch**; the monitoring reference window is reset.
- [ ] The `β=0` control test passes in CI on every change — the agent must still report `no_correlation` where none exists.

---

*Reminder, stated everywhere: P21 is **observational only — not investment advice, not prediction, not a trading signal**. Correlation is not causation, and a correlation that held yesterday is not guaranteed to hold tomorrow. The monitoring and continual-learning loop exists precisely so the system keeps saying "no reliable signal" honestly, rather than parroting a stale number.*
