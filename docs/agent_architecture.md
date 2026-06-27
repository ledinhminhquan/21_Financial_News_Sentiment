# P21 — Agent Architecture

**Project:** Financial News Sentiment Analysis + Market Correlation (`finsent`)
**Author:** Le Dinh Minh Quan (23127460) · NLP in Industry — Final Assignment (21st / custom project)
**Module:** `src/finsent/agent/`
**Canonical label order (load-bearing):** `0 = negative · 1 = neutral · 2 = positive`. Per-article numeric score: `negative = −1 · neutral = 0 · positive = +1`. The aggregated sentiment index over a window = the **mean** of per-article scores.

> **Read first.** This agent is **observational, not advisory.** It classifies sentiment, builds a sentiment-index time series, detects shifts, and reports an *historical, significance-gated* correlation between sentiment and a stock-index return series. It produces **no recommendation, no forecast, and no trade signal**, and emits no auto-action. Correlation is not causation. These constraints are wired into the finite-state machine itself (see D5 and the LLM brain section), not just stated in prose.

---

## 1. Overview — what the agent is and why it is a finite-state machine

The mandatory agentic component of P21 is a **deterministic finite-state machine (FSM)** that turns a raw batch of dated news items (optionally accompanied by a price series) into a structured, auditable report. It is deterministic by design: given the same inputs and the same `AgentConfig` / `MarketConfig`, it always produces the same states, the same gate outcomes, and the same verdict. No sampling, no temperature, no hidden randomness inside the control flow. This is what lets the offline synthetic spine (§7) assert exact, known-answer outcomes in CI.

The FSM has **five decision points (D1–D5)**. Each is a gate: it reads a single, concrete *intermediate signal* computed by the preceding stage, compares it against a locked threshold from `AgentConfig` or `MarketConfig`, and either passes control forward (with possibly reduced data) or short-circuits to a safe, explicitly-labelled "I cannot claim this" outcome. Crucially, **every gate has a defined fail branch** — the agent is never forced to fabricate a number it cannot support. The two abstention gates (D3 calibrated abstention, D5 significance gating) are the heart of the system's value-add: they encode the project's central ethical stance that *overconfidence in finance is dangerous* and *a spurious correlation is worse than no correlation.*

The agent is **not** a re-implementation of the classifier, aggregator, or correlation math. Those live in `models/`, `aggregate/`, and `market/` and are deterministic algorithms in their own right. The agent **orchestrates** them, applies the gates, records an audit trail (`ToolTrace`), and renders the final verdict. The only learned component anywhere in the pipeline is the sentiment classifier; everything the agent does on top of it is rule-based and therefore fully testable offline.

```
        ┌──────────────────────────────────────────────────────────────────────────┐
        │                         finsent AGENT  (deterministic FSM)                 │
        │                                                                            │
  batch │   D1            D2              D3                 D4            D5         │
  of    │  INGEST  ──▶  CLASSIFY  ──▶  ABSTENTION  ──▶  AGGREGATE  ──▶  CORRELATE    │
  dated │  gate         per-article    drop low-conf     + coverage      + lead-lag  │  ──▶  report
  news  │   │           sentiment +    / low-margin       gate +         + SIGNIF.   │      (+ disclaimer)
 (+price)│  │           confidence     articles           z-score        GATING      │
        │   ▼            ▼              ▼                  shift (D4)     ▼           │
        │ "insufficient  (uncertain    (excluded from    "low-coverage  "no reliable │
        │   input"        flagged)      the index)         index"        correlation"│
        └──────────────────────────────────────────────────────────────────────────┘
                                          (every stage appends to ToolTrace)
```

---

## 2. State machine — stages, transitions, and the signal each gate reads

The FSM runs the five stages strictly in order. Control only advances when a gate passes; on a hard failure (D1) the run terminates early with a labelled outcome; on a soft failure (D3, D4, D5) the run continues but the corresponding claim is suppressed or downgraded. Each stage appends one or more entries to the `ToolTrace` audit log (§4).

| State | Stage | Reads (intermediate signal) | Writes | Next on pass | Next on fail |
|---|---|---|---|---|---|
| `S0 → S1` | **D1 Ingest** | batch size; per-item dated-text validity | validated article list | `S1` Classify | **TERMINATE** → `insufficient_input` |
| `S1 → S2` | **D2 Classify** | per-article model output → top prob + top1−top2 margin | per-article label, score, confidence, margin | `S2` Abstention | (no hard fail; feeds D3) |
| `S2 → S3` | **D3 Abstention** | per-article top prob vs `abstain_min_conf`; margin vs `abstain_min_margin` | `kept` / `uncertain` flag per article | `S3` Aggregate | per-article: mark `uncertain`, **exclude from index** |
| `S3 → S4` | **D4 Aggregate + shift** | window coverage fraction; window→window z-score | daily/weekly index series; shift flags | `S4` Correlate | downgrade → `low_coverage_index`; **no shifts claimed** |
| `S4 → S5` | **D5 Correlate + report** | best-lag `|r|`; p-value; aligned n | correlation verdict, best lag, r, p | `S5` Report (signal) | **ABSTAIN** → `no_meaningful_correlation` |

The two *kinds* of failure matter:

- **D1 is a hard gate.** If there is not enough usable input, no amount of downstream cleverness can fix it, so the agent terminates with `insufficient_input` rather than producing a hollow report.
- **D3, D4, D5 are graceful-degradation gates.** Each one *removes a claim* rather than the whole run. D3 removes individual low-confidence articles from the index. D4 declines to assert shifts (and labels the index low-coverage) when too few windows have enough confident articles. D5 declines to assert any correlation when the statistical evidence is weak. The run still completes and still returns everything it *can* legitimately support, alongside the explicit abstentions.

---

## 3. The five decision points in detail

All thresholds below are the **locked defaults**. Classification/aggregation thresholds live in `AgentConfig` (D1–D4); correlation thresholds live in `MarketConfig` (D5). The agent never hard-codes these inline — they are read from config so a run can be reproduced and a grader can audit them.

### D1 — Ingest gate (hard gate)

**Purpose.** Refuse to analyze a batch that is too small or too malformed to yield a meaningful sentiment index or a statistically usable correlation. A 2-article batch cannot support a daily index, let alone a lead-lag cross-correlation.

**Intermediate signal it reads.**
- The number of articles that survive validation (each must have a parseable date and non-trivial text).
- Per-article text length, to drop empty / junk items before they reach the classifier.

**Thresholds (`AgentConfig`).**
- `min_articles = 5` — the minimum batch size to proceed at all.
- `min_chars = 10` — the minimum character length for an item to count as a valid article.

**Branches.**
- **Pass** (≥ `min_articles` valid, dated items): advance to D2 with the validated list.
- **Fail** (too few valid items): **terminate** the run with verdict `insufficient_input`. No classification, no index, no correlation is attempted. The `ToolTrace` records the count seen vs the threshold.

### D2 — Per-article classification

**Purpose.** Assign each surviving article a sentiment label and a *confidence* that downstream gates (D3) can trust. This is the one stage backed by a learned model.

**Intermediate signal it produces (and that D3 reads).** For each article, the classifier (fine-tuned FinBERT-family core by default; TF-IDF/LogReg or the finance-lexicon stub in the offline spine) emits a probability over `{neg, neu, pos}`. The agent records:
- the predicted **label** and its numeric **score** (`neg = −1, neu = 0, pos = +1`),
- the **top probability** (`max p`), used as the confidence,
- the **top1 − top2 margin**, used as a second, complementary certainty signal.

> **Load-bearing gotcha — map by label name, never by index.** Each model's native `id2label` differs (`ProsusAI/finbert` is *positive-first*; `yiyanghkust/finbert-tone` is *neutral-first*). The classifier in `models/` remaps every model to the canonical `{neg:0, neu:1, pos:2}` **by label name** before the agent ever sees a prediction. The agent therefore always reasons in canonical order; a silent index-based remap would corrupt every score and every downstream gate.

**Branches.** D2 has no hard fail of its own — every validated article gets classified. Its output is the gating signal for D3. (If no model is available, the deterministic lexicon stub runs, so the agent never blocks on a missing checkpoint.)

### D3 — Calibrated abstention (the first abstention gate)

**Purpose.** Drop articles the classifier is not confident about, so they do not pollute the sentiment index. *Overconfidence in finance is dangerous*; an uncertain "positive" call on an ambiguous headline should not move the index as if it were a sure thing. This gate is the direct reuse of P11's calibration/abstention harness, applied per-article.

**Intermediate signal it reads.** The two certainty signals from D2:
- **top probability** (the model's confidence in its chosen class), and
- **top1 − top2 margin** (how decisively it preferred that class over the runner-up).

**Thresholds (`AgentConfig`).**
- `abstain_min_conf = 0.45` — articles whose top probability is below this are abstained.
- `abstain_min_margin = 0.10` — articles whose top1−top2 margin is below this are abstained, *even if* their top probability clears `abstain_min_conf` (a near-tie between two classes is itself low-information).

**Branches.**
- **Keep** (top prob ≥ `0.45` **and** margin ≥ `0.10`): the article's score contributes to the aggregated index.
- **Abstain** (either condition fails): the article is flagged `uncertain` and **excluded from the index computation**. It is *not* deleted from the report — it is retained and shown as abstained, so coverage is transparent. The abstention rate is a reported metric (risk-coverage, accuracy-on-accepted), which is the agentic value-add over a plain classifier.

This is calibrated abstention, not naive thresholding: the upstream model is temperature-scaled (ECE-minimized) during training, so a `0.45` probability means roughly what it says, and the margin guard catches the residual near-tie cases that a single-probability threshold misses.

### D4 — Temporal aggregation + coverage gate + z-score shift detection

**Purpose.** Turn the surviving (kept) per-article scores into a daily/weekly **sentiment-index time series**, but only assert that index — and any *shifts* in it — where the underlying coverage is sufficient to be meaningful. This stage reuses P18's temporal alignment (look-ahead-safe joins; align each news item to the correct trading day) and P12's drift/shift-detection scaffolding.

**Intermediate signals it reads.**
1. **Per-window coverage** — within each window (day or week), the count of *kept* (non-abstained) articles, and across the series, the fraction of windows that meet the per-window minimum.
2. **Window-to-window z-score** — the standardized change of the index between consecutive windows, used to flag regime shifts.

**Thresholds (`AgentConfig`).**
- `min_articles_per_window = 3` — a window needs at least this many kept articles for its index value to be trusted.
- `min_index_coverage = 0.4` — at least this fraction of windows must clear `min_articles_per_window` for the *overall* index to be reported as reliable.
- `shift_zscore = 1.5` — a window-to-window standardized change with absolute z-score ≥ this is flagged as a sentiment shift.

**Branches.**
- **Pass** (coverage ≥ `0.4`): emit the daily/weekly index; emit any windows whose |z| ≥ `1.5` as detected shifts; advance to D5 with the index series.
- **Low coverage** (coverage < `0.4`): downgrade the verdict to `low_coverage_index`. The index is still returned but flagged as thin, and **no shifts are claimed** (a z-score over a sparsely-covered window is noise, not signal). The run still proceeds to D5, but D5 will itself almost always abstain on a thin, noisy index — the two gates reinforce each other.

The index value for each sufficiently-covered window is the **mean per-article score** over the kept articles in that window (range `[−1, +1]`), which is exactly the quantity the synthetic spine bakes the lead-lag relationship into (§7).

### D5 — Market correlation + report gate (the significance-gated abstention)

**Purpose.** Correlate the aggregated sentiment index against the stock-index **return** series and report a correlation **only when it is statistically defensible**. This is the second, and most consequential, abstention gate: it is the line of code that stops the system from publishing a misleading "sentiment predicts the market" number off a small, noisy sample. It encodes the project's ethics directly.

**Intermediate signals it reads.** Computed in `market/` and `analysis/`:
- **Returns, not levels.** Correlation is run on returns `r_t = ln(P_t / P_{t−1})`, never raw price levels (which are non-stationary and produce spurious correlations).
- **Lead-lag cross-correlation.** `corr(sentiment_{t−k}, return_t)` is computed for every lag `k ∈ [−max_lag, +max_lag]`. The **best lag** is the `k` maximizing `|r|`. `k > 0` means sentiment *leads* returns; `k < 0` means returns lead sentiment (possible reverse causality).
- **Pearson r and its p-value.** The p-value uses a numpy t-approximation (no scipy dependency). The aligned sample size **n** is tracked.

**Thresholds (`MarketConfig`).**
- `max_lag = 5` — the lead-lag search spans `[−5, +5]` days.
- `require_significant_corr = True` — the gate is armed; the agent must not report an unsupported correlation.
- `min_abs_corr = 0.2` — the best-lag `|r|` must reach this magnitude.
- `significance_alpha = 0.05` — the best-lag correlation's p-value must be below this.
- (A practical aligned-sample floor of roughly `n ≥ 30` points is also required; on the offline spine this is satisfied by `n_days = 180`.)

**Branches.**
- **Report a correlation** (best-lag `|r| ≥ 0.2` **and** `p < 0.05` **and** enough aligned points): emit the verdict `correlation_detected` with the best lag, r, p, and the directional reading (e.g., "sentiment leads returns by ~2 days, r ≈ 0.44, p < 0.05"), wrapped in the non-advice disclaimer.
- **Abstain** (`|r| < 0.2`, **or** `p ≥ 0.05`, **or** too few aligned points): emit the verdict **`no_meaningful_correlation`** — *"no reliable correlation between sentiment and market returns at the tested lags."* This is the correct, designed outcome for the `β = 0` control series (§7), and the safeguard against multiple-comparison artifacts from searching 11 lags (a Bonferroni-style caution is stated in the report).

---

## 4. The `ToolTrace` audit log

Every stage and every gate writes an entry to a structured **`ToolTrace`** — the agent's tamper-evident audit trail. Because the FSM is deterministic, the trace is a *complete and reproducible* record of why the agent reached its verdict, which is essential for a finance-adjacent system where "show your work" is non-negotiable and for the grading harness that replays runs.

Each `ToolTrace` entry records, at minimum:
- the **stage / decision id** (`D1`…`D5`),
- the **intermediate signal value(s)** observed (e.g., `n_valid = 7`, `top_prob = 0.41`, `margin = 0.06`, `coverage = 0.62`, `best_lag = 2`, `r = 0.44`, `p = 0.003`, `n = 178`),
- the **threshold(s)** compared against (read from `AgentConfig` / `MarketConfig`, recorded inline so the audit is self-contained),
- the **branch taken** (`pass` / `abstain` / `terminate` / `low_coverage` / `keep` / `drop`),
- a short **human-readable note**.

The trace lets a reader answer, for any run: *which articles were abstained and why, how many windows were too thin, what the best lag was, and whether the correlation cleared both the magnitude and the significance thresholds.* The API returns the verdict and the headline numbers; the trace (and the autoreport built from it) carries the full provenance. No claim in the final report exists without a corresponding trace entry justifying it.

---

## 5. The optional LLM "brain" — off by default, advisory, never authoritative

The agent can *optionally* consult a cloud LLM (Anthropic; `claude-haiku-4-5` referenced in the brief), controlled by `llm_fallback_enabled = False`. **It is off by default and the agent runs fully on the deterministic FSM above.** It activates only if a key is configured.

Strict constraints, enforced by construction:
- **Advisory only.** When on, the LLM produces at most a **single neutral, one-sentence gloss** summarizing the already-computed result in plain language.
- **It never changes anything load-bearing.** It cannot alter a label, a per-article score, the sentiment index, a detected shift, the correlation verdict, or any gate outcome. All numbers and decisions come from the deterministic FSM; the LLM only narrates them.
- **It never gives investment advice.** It is prohibited from producing a recommendation, forecast, price target, or trade signal. The non-advice disclaimer is attached regardless of whether the brain is on or off.

In other words, turning the brain on cannot make the agent *less* safe or *less* deterministic in any way that matters — the verdict is identical with the brain off; only an optional human-readable sentence is added. This is deliberate: the agentic intelligence lives in the calibrated gates, not in a free-text model.

---

## 6. Value-add — why this is more than a classifier

A plain sentiment classifier would label headlines and stop. The `finsent` agent adds four capabilities, each tied to a specific gate:

1. **Calibrated abstention (D3).** Low-confidence and near-tie articles are excluded from the index rather than silently moving it. Overconfidence is treated as a hazard; abstention rate and accuracy-on-accepted are first-class metrics.
2. **Temporal aggregation (D4).** Per-article sentiment becomes a daily/weekly **index time series** with look-ahead-safe alignment — a quantity you can actually plot against the market and reason about over time.
3. **Shift / regime detection (D4).** Z-score change-points surface *when* sentiment moved, gated on coverage so thin windows do not manufacture phantom shifts.
4. **Significance-gated, observational market correlation (D5).** A returns-vs-sentiment lead-lag analysis that **reports a number only when it survives both a magnitude and a significance test**, and otherwise abstains. This is the enhancement that distinguishes P21 — and it is framed strictly as historical observation, never prediction.

The two abstention gates (D3, D5) are the conceptual core: the agent's competence is shown as much by *what it refuses to claim* as by what it reports.

---

## 7. Worked example traces (offline synthetic spine)

The synthetic spine (`data/synth_news.py`) drives both the headlines and the price series from one latent daily "market mood." A finance-lexicon template embeds the gold label in each headline (so the index is recoverable), and the price return is `return_t = β · sentiment_{t−lag} + ε_t`. With a positive `β` and `lag = 2`, the sentiment index **genuinely leads** returns by 2 days — a real, recoverable signal. A separate `β = 0` **control** series has *no* link, and the agent must report no correlation. Verified offline numbers: classifier acc ≈ 0.93, macro-F1 ≈ 0.93; the agent recovers the baked-in lead-lag (sentiment leads returns ≈ 2 days, r ≈ 0.44) and the control reports `no_correlation`; all five decisions fire.

### Trace A — the real signal (β > 0, baked-in lag = 2): agent recovers the lead-lag

| Step | Signal observed | Threshold | Branch |
|---|---|---|---|
| **D1 Ingest** | `n_valid = 1200` dated articles, all ≥ 10 chars | `min_articles = 5`, `min_chars = 10` | **pass** |
| **D2 Classify** | per-article `{neg/neu/pos}` + top prob + margin (lexicon stub, canonical order) | — | classified |
| **D3 Abstention** | e.g. ~8% of articles below `0.45` conf or `0.10` margin | `abstain_min_conf = 0.45`, `abstain_min_margin = 0.10` | **drop those; keep the rest** |
| **D4 Aggregate + shift** | coverage ≈ 0.95 of 180 windows ≥ 3 kept articles; several |z| ≥ 1.5 shifts | `min_index_coverage = 0.4`, `min_articles_per_window = 3`, `shift_zscore = 1.5` | **pass → emit index + shifts** |
| **D5 Correlate** | best lag `k = +2` (sentiment leads), `r ≈ 0.44`, `p < 0.05`, `n ≈ 178` | `min_abs_corr = 0.2`, `significance_alpha = 0.05`, `max_lag = 5` | **report → `correlation_detected`** |

**Verdict:** *"Over the observed window, the daily sentiment index leads index returns by ~2 days (Pearson r ≈ 0.44, p < 0.05, n ≈ 178). Observational only; correlation is not causation; not investment advice."*

### Trace B — the control (β = 0): agent abstains, no hallucinated signal

| Step | Signal observed | Threshold | Branch |
|---|---|---|---|
| **D1 Ingest** | same 1200 valid dated articles | `min_articles = 5` | **pass** |
| **D2 Classify** | identical per-article sentiment + confidence | — | classified |
| **D3 Abstention** | same ~8% abstained | `0.45` / `0.10` | drop / keep |
| **D4 Aggregate + shift** | same well-covered index + shifts (sentiment side is unchanged) | `0.4` / `3` / `1.5` | **pass → emit index** |
| **D5 Correlate** | best-lag `|r| ≈ 0.05`, `p ≫ 0.05` across all lags `[−5, +5]` | `min_abs_corr = 0.2`, `significance_alpha = 0.05` | **ABSTAIN → `no_meaningful_correlation`** |

**Verdict:** *"No reliable correlation between sentiment and market returns at any tested lag (|r| below 0.2 and/or p ≥ 0.05). Reporting no signal."* The control proves the gate works: an unrelated price series produces **no** fabricated correlation, even though the sentiment index itself is healthy.

The contrast between Trace A and Trace B is the key acceptance test for the agent: **same sentiment pipeline, different price series → correctly different correlation verdicts.** D5 is what makes that possible.

---

## 8. Configuration reference (locked defaults)

| Param | Config | Used by | Default | Meaning |
|---|---|---|---|---|
| `min_articles` | `AgentConfig` | D1 | `5` | minimum valid articles to run |
| `min_chars` | `AgentConfig` | D1 | `10` | minimum article text length |
| `abstain_min_conf` | `AgentConfig` | D3 | `0.45` | minimum top probability to keep an article |
| `abstain_min_margin` | `AgentConfig` | D3 | `0.10` | minimum top1−top2 margin to keep an article |
| `min_articles_per_window` | `AgentConfig` | D4 | `3` | kept-article floor per window |
| `min_index_coverage` | `AgentConfig` | D4 | `0.4` | fraction of windows that must clear the floor |
| `shift_zscore` | `AgentConfig` | D4 | `1.5` | |z| to flag a sentiment shift |
| `max_lag` | `MarketConfig` | D5 | `5` | lead-lag search span `[−5, +5]` days |
| `require_significant_corr` | `MarketConfig` | D5 | `True` | arm the significance gate |
| `min_abs_corr` | `MarketConfig` | D5 | `0.2` | minimum best-lag `|r|` to report |
| `significance_alpha` | `MarketConfig` | D5 | `0.05` | p-value threshold to report |
| `llm_fallback_enabled` | `AgentConfig` | brain | `False` | optional advisory gloss; off by default |

All decisions are computed on **returns**, in **canonical label order** (`neg/neu/pos`), with **mapping by label name**, and every step is recorded in the `ToolTrace`. The agent reports what it can defend and abstains, explicitly and observably, on everything else.
