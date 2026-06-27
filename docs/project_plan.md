# P21 — Financial News Sentiment Analysis + Market Correlation — Project Plan

**Author:** Le Dinh Minh Quan (23127460) · **Course:** NLP in Industry — Final Assignment (21st / custom project)
**Package:** `finsent` · **Folder:** `21_Financial_News_Sentiment`
**Status:** Stack + design LOCKED (see [`DESIGN_BRIEF.md`](DESIGN_BRIEF.md)). This plan operationalizes the locked brief into milestones, a pipeline, a risk register, and a work breakdown.

> **License posture up front (read before planning anything).** The canonical training corpus (Financial PhraseBank, `takala/financial_phrasebank`) is **CC-BY-NC-SA-3.0 — NON-COMMERCIAL** ⚠️. Every real market-price route (Yahoo/`yfinance`, Stooq, FRED-S&P, vnstock) is **redistribution-restricted** ⚠️. Therefore the plan is built around an **offline synthetic spine as the default deliverable path**, with NC / restricted assets used only for academic citation and runtime-only pulls. These constraints shape the timeline and the risk register below, not just the ethics section.

---

## 1. Goals and scope

**In scope (the agreed three-part deliverable):**

1. **Classification** — classify English (optionally Vietnamese, flagged extension) financial-news items into **negative / neutral / positive** using a fine-tuned **FinBERT-family** classifier, benchmarked against the proposal-required classical baselines.
2. **Temporal aggregation** — aggregate per-article sentiment (`neg = −1, neu = 0, pos = +1`) into a **daily/weekly sentiment-index** time series and detect **sentiment shifts**.
3. **Market correlation (the enhancement)** — correlate the aggregated sentiment index against a **stock-index return series** as an **observational, significance-gated** historical analysis (Pearson + lead-lag), framed against the Vietnamese market / VN-Index in the title but defaulting to a synthetic index offline.

**Final product:** a FastAPI service (`POST /analyze`) + a Gradio **dashboard** (sentiment timeline, pos/neg/neu ratios, sentiment-vs-market overlay) + Docker + HF Space.

**Canonical label order (load-bearing, fixed in `config.py`):** `0 = negative · 1 = neutral · 2 = positive`. Per-article score `neg = −1 / neu = 0 / pos = +1`; the **sentiment index per window = mean of per-article scores**.

**Out of scope (stated as hard non-goals):** investment prediction, trade signals, recommendations, or any auto-action. This is observational only — see the ethics framing in the brief (§10).

**Definition of done:**

- Offline path (`use_hf=False`, `price_source="synthetic"`) runs `classify → aggregate → correlate → agent → eval → tests` with **no torch and no network**, deterministically.
- The agent **recovers the baked-in lead-lag** (sentiment leads returns ≈ 2 days, r ≈ 0.44) and the **β = 0 control reports `no_correlation`** (no hallucinated signal).
- All **5 agent decision points** (D1–D5) fire and are unit-tested.
- Verified offline target (lexicon classifier + synthetic spine): **acc ≈ 0.93, macro-F1 ≈ 0.93**.
- Every NC / restricted asset is flagged inline in the repo and docs.

---

## 2. Pipeline diagram

```
            ┌──────────────────────── OFFLINE SYNTHETIC SPINE (no torch / no network — DEFAULT) ────────────────────────┐
            │  synth_news.py: dated finance headlines w/ EMBEDDED GOLD label  (latent "market mood" → daily label dist.) │
            │  synth price:  return_t = β · sentiment_index_{t−lag} + ε_t      (+ a β=0 CONTROL series w/ no link)        │
            └───────────────────────────────────────────────┬──────────────────────────────────────────────────────────┘
                                                             │
   dated news ──▶ [D1] INGEST GATE ──────────────────────────┤  min_articles=5, min_chars=10  → else "insufficient input"
   (batch +       valid dated articles?                       │
    optional                                                  ▼
    prices)    [TRAINABLE CORE — the ONLY learned component]
               FinBERT-family classifier (fine-tuned ProsusAI/finbert, fixed head {0:neg,1:neu,2:pos})
               vs. TF-IDF + LinearSVC / LogReg   vs. Loughran-McDonald lexicon   vs. majority(neutral) / random
                                                             │
               [D2] per-article sentiment + calibrated confidence (top-prob, top1−top2 margin)
                                                             │
               [D3] CALIBRATED ABSTENTION ───────────────────┤  drop conf<0.45 OR margin<0.10 from the index
                                                             ▼
               temporal AGGREGATION → daily/weekly SENTIMENT INDEX (mean score per window)
                                                             │
               [D4] AGGREGATE + SHIFT GATE ──────────────────┤  coverage≥0.4, ≥3 art/window; z-score shift detect (1.5σ)
                                                             ▼
               MARKET CORRELATION (observational): returns (not levels) → Pearson r + p (numpy t-approx)
                                                  + lead-lag cross-corr over k ∈ [−max_lag, +max_lag]
                                                             │
               [D5] CORRELATE + REPORT GATE ─────────────────┤  report ONLY if |r|≥min_abs_corr AND p<alpha
                                                             ▼            else → "no meaningful correlation"
               DASHBOARD + report (sentiment timeline · pos/neg/neu ratios · sentiment-vs-market overlay · DISCLAIMER)
                                                             │
               (optional) LLM brain (anthropic, OFF by default) → advisory one-sentence gloss; NEVER advice, NEVER edits labels/index/verdict
```

**What is trained = exactly one thing:** the financial-sentiment classifier. Aggregation, shift detection, and correlation are deterministic algorithms — which is *why* the synthetic spine can isolate the classifier as the only measured component, and why the correlation code is unit-testable against the baked-in ground truth.

---

## 3. Milestones and timeline

Planned over **10 working weeks** (a single student author; see §6 for the work breakdown). Effort is front-loaded onto the synthetic spine because every downstream module is testable against it, and onto licensing because the NC/redistribution constraints gate what can ship.

### Milestone table

| # | Milestone | Key deliverables | Primary modules | Depends on | Est. duration | Compute |
|---|---|---|---|---|---|---|
| **M0** | Research + license lock | Stack/dataset/model/license audit folded into `DESIGN_BRIEF.md` (DONE); per-model `id2label` remaps recorded; NC/restricted flags catalogued | `docs/` | — | 0.5 wk | CPU |
| **M1** | Repo scaffold + config | `src/finsent/` module tree, `config.py` dataclasses (`DataConfig`/`AgentConfig`/`market.*` thresholds), logging, model registry, `requirements*.txt`, Makefile, CI skeleton (reuse P02/P11 templates) | `config.py`, `models/registry`, `monitoring/` | M0 | 0.5 wk | CPU |
| **M2** | Synthetic spine + finance lexicon | `data/synth_news.py` (latent market-mood → daily label dist., embedded-gold headlines, `n_news=1200`, `n_days=180`, `seed=42`); `data/lexicon.py` (incl. **implicit** sentiment terms); correlated price `return_t = β·sentiment_{t−lag}+ε` **+ a β=0 control**; lexicon/stub classifier | `data/` | M1 | 1.0 wk | CPU |
| **M3** | Classifier fine-tune + TF-IDF/lexicon baselines | Fine-tune `ProsusAI/finbert` (fixed head `{0:neg,1:neu,2:pos}`) on PhraseBank `sentences_allagree` (+ report `75agree`); zero-shot FinBERT refs remapped by **label name**; TF-IDF + LinearSVC/LogReg; Loughran-McDonald lexicon; majority + random | `training/`, `models/classifier`, `analysis/` | M2 | 1.5 wk | **Colab T4/L4** (A100 only if grid-searching) |
| **M4** | Temporal aggregation + shift detection | Dated-news → windowed daily/weekly index (look-ahead-safe joins, reuse P18); z-score / CUSUM change-points (`shift_zscore=1.5`); coverage gate (`min_index_coverage=0.4`, `min_articles_per_window=3`) | `aggregate/`, `monitoring/` (reuse P12) | M2, M3 | 1.0 wk | CPU |
| **M5** | Market-correlation module | Log-returns (never levels); Pearson r + p-value (**numpy t-approximation, no scipy**); lead-lag cross-correlation over `k ∈ [−max_lag,+max_lag]` (`max_lag=5`); **significance gating** (`min_abs_corr=0.2`, `alpha=0.05`); known-answer + β=0 control tests | `market/`, `analysis/` | M2, M4 | 1.0 wk | CPU |
| **M6** | The agent (5-decision FSM) | Deterministic FSM wiring D1→D5 with `AgentConfig` thresholds; calibrated abstention; optional anthropic brain **OFF by default** (advisory gloss only); per-decision unit tests | `agent/` | M3, M4, M5 | 1.0 wk | CPU |
| **M7** | Eval harness + calibration | Accuracy + **Macro-F1** (primary), per-class P/R/F1, weighted-F1, confusion; **ECE** + reliability diagram + temperature scaling; risk-coverage / accuracy-on-accepted; correlation r/p/best-lag; autoreport | `analysis/`, `grading/`, `autoreport/` | M3–M6 | 1.0 wk | CPU (T4 to refresh transformer numbers) |
| **M8** | Dashboard + API + deploy | FastAPI `POST /analyze` (per-article sentiment + index series + shifts + gated correlation + disclaimer); Gradio dashboard (timeline / ratios / sentiment-vs-market overlay); Dockerfile; HF Space | `api/`, `app/`, `deploy/` | M6, M7 | 1.0 wk | CPU |
| **M9** | Docs, notebooks, ethics, hardening | 10 Section-I doc topics; demo notebooks; ethics + limitations + licensing pages; robustness checks (imbalance, short-window spurious corr, distribution shift); final report | `docs/`, `notebooks/` | M0–M8 | 1.0 wk | CPU |

**Critical path:** M0 → M1 → M2 → (M3 ∥ M4) → M5 → M6 → M7 → M8 → M9. M2 (the synthetic spine) is the highest-leverage item: it unblocks M4/M5/M6 testing independently of the transformer, so it must land early and correct. M3 (the only GPU-bound milestone) can run in parallel with M4 once M2 exists.

**Buffer:** ~1 week of slack is distributed across M3 (fine-tuning iteration) and M8 (deploy friction on HF Spaces). The **Vietnamese extension is explicitly out of the critical path** — attempted only if M0–M9 finish early, and shipped as a flagged, unvalidated stretch (see risk R9).

---

## 4. Risk register

Likelihood/impact on a Low/Med/High scale. The first two rows are the load-bearing licensing risks that define the project's posture.

| ID | Risk | L | I | Mitigation | Owner |
|---|---|---|---|---|---|
| **R1** | **Dataset NC licensing** — Financial PhraseBank + several derivatives are **CC-BY-NC-SA-3.0** ⚠️; NC + ShareAlike inherit into any redistributed derivative | High | High | Use PhraseBank for **academic training/reporting with citation only**; never redistribute weights/derivatives as commercial; flag inline in repo. Keep MIT substitutes (`zeroshot/twitter-financial-news-sentiment`, `TheFinAI/fiqa-...`, `Jean-Baptiste/financial_news_sentiment`) for any commercial-clean run. **Synthetic spine carries no license encumbrance** and is the default. | Author |
| **R2** | **Market-data licensing** — Yahoo/`yfinance`, Stooq, FRED-S&P, **vnstock** are all redistribution-restricted ⚠️ (vnstock + FRED-S&P explicitly NC / pre-approval) | High | High | **Default = synthetic price series.** Real routes are flag-gated, **pulled at runtime, never committed** (no CSVs in git); store only derived correlation outputs/plots. Document each route's restriction. | Author |
| **R3** | **Spurious correlation** on short windows / multiple-lag testing (Bonferroni problem) | High | Med | **Significance gating is a first-class agent gate (D5):** report only if `|r|≥0.2` and `p<0.05` and `n≳30`; disclose Bonferroni risk across lags; β=0 control test asserts the agent abstains. Correlate **returns, not price levels** (avoid spurious trending). | Author |
| **R4** | **Class imbalance** — PhraseBank is ~59% neutral; accuracy is misleading | High | Med | **Macro-F1 as the primary headline metric** (not accuracy); per-class P/R/F1 with focus on rare negatives; class weights; confusion-matrix narrative; majority(neutral) floor baseline to expose any model that just predicts neutral. | Author |
| **R5** | **Non-stationarity / regime breaks** — return distributions and sentiment-price coupling drift over time | Med | High | Use **log-returns** (stationarized); rolling-window correlation to expose instability; shift/regime detection (M4) surfaces breaks; look-ahead-safe joins (align each item to the *next* tradable return); state the limitation prominently. | Author |
| **R6** | **`id2label` mismatch silently corrupts predictions** — ProsusAI/finbert is positive-first, yiyanghkust/finbert-tone neutral-first, twitter set has Bearish/Bullish **swapped** | Med | High | **Map predictions by LABEL NAME, never by index;** remaps recorded in the model registry; a unit test asserts each remap round-trips to the canonical `{0:neg,1:neu,2:pos}`. | Author |
| **R7** | **Overconfidence in finance** — uncalibrated high-confidence wrong calls | Med | High | **ECE + temperature scaling + calibrated abstention** (D3) are core, not optional; risk-coverage curve reported; low-confidence articles excluded from the index rather than presented as certain. | Author |
| **R8** | **No license on ProsusAI/finbert HF card** (Apache-2.0 lives only in the upstream GitHub LICENSE) ⚠️ | Med | Med | Cite the **GitHub** Apache-2.0 LICENSE in docs, not the silent HF card; keep `mrm8488/distilroberta-...` (**Apache-2.0 on card**) as the license-clean fallback core. | Author |
| **R9** | **Vietnamese extension is unvalidated** — no validated VN financial-sentiment model/dataset; the one VN dataset is unlicensed, single-uploader, label legend unverified; phobert-v2 is **AGPL-3.0** ⚠️ | Med | Low | Treat VN as an **explicitly flagged, out-of-critical-path stretch**; default backbone `vinai/phobert-base` (**MIT**), avoid AGPL v2 for any shippable path; state plainly that no validated VN financial benchmark exists. | Author |
| **R10** | **Loughran-McDonald dictionary not on HF** (Notre Dame SRAF) | Low | Low | Ship a **compact in-repo LM-style lexicon** with attribution; full LM sourced from sraf.nd.edu under free academic use; VADER as a synthetic-spine stand-in. | Author |
| **R11** | **PhraseBank HF loader is fragile** — Dataset Viewer 500s, custom loader, `trust_remote_code=True` | Low | Med | Pin the load call (`load_dataset(..., "sentences_allagree", trust_remote_code=True)`); validate schema/labels against the paper, not the broken viewer; **synthetic spine means CI never depends on this download.** | Author |
| **R12** | **Single-author scheduling risk** — one person across 10 modules | Med | Med | Front-load the synthetic spine (M2) so modules are independently testable; ~1 wk buffer on M3/M8; VN extension droppable; reuse P02/P11/P12/P18 templates to cut net-new code. | Author |

---

## 5. Resource needs

**Compute (Colab tiers — only M3/M7 touch the GPU):**

| Stage | Recommended | Why | Fallback |
|---|---|---|---|
| Synthetic spine, aggregation, correlation, agent, dashboard, all CI/tests | **CPU** | No torch / no network by design; deterministic | — (this is the default and the graded path) |
| FinBERT fine-tune (M3) | **Colab T4 / L4** | `ProsusAI/finbert` is BERT-base (~110M); a fixed-head fine-tune on PhraseBank `allagree` (2,264 rows) is small | T4 free tier is sufficient; CPU is feasible but slow |
| Hyperparameter grid / multiple-config runs (M3) | **Colab A100** (optional) | Only if sweeping configs (`allagree`/`75agree`/`66agree`/`50agree`) or LR/epoch grids | T4 + fewer runs |
| **H100** | **Not required** | No large-model pretraining; the trainable core is a single BERT-base head fine-tune | n/a |

**Accounts / services:**

- **HF Pro** — optional; useful for HF Space hosting headroom and faster Hub pulls, not required for the graded offline path.
- **Anthropic API key** — optional; only to enable the advisory LLM brain (`llm_fallback_enabled=False` by default, `claude-haiku-4-5` if a key is set). The agent runs fully without it.
- **GitHub** — repo + CI.

**Data / artifacts:**

- Committed: synthetic spine (generator + seed), compact in-repo LM-style lexicon, derived correlation outputs/plots, model registry config.
- **Never committed:** real market-price CSVs (redistribution-restricted), PhraseBank-derived weights for commercial use.
- Pulled at runtime only (flag-gated): real index series (Yahoo/Stooq/FRED/vnstock), PhraseBank via `load_dataset`.

**Reuse (cuts net-new code substantially):** P11 (transformer-vs-TF-IDF classifier + calibration/ECE + abstention), P12 (drift/monitoring → shift detection + coverage gate), P18 (temporal alignment / look-ahead-safe joins), P02/P11 templates (repo layout, config dataclasses, logging, registry, autoreport, grading, CLI/API). **New for P21:** the finance sentiment classifier + lexicon, the dated-news + correlated-price synthetic generator, the temporal sentiment-index aggregation + shift detection, the significance-gated market-correlation module, and the sentiment agent.

---

## 6. Division of work

This is a **single-author** project (Le Dinh Minh Quan, 23127460). The "division" is therefore a **work-stream decomposition** for sequencing and self-review, not a multi-person split. Each stream maps to milestones and is reviewable in isolation thanks to the synthetic spine.

| Work stream | Milestones | Reviewable artifact / gate |
|---|---|---|
| **Research & licensing** | M0 | Locked brief; per-asset license flags; remap table |
| **Platform & config** | M1 | Module tree + `config.py` thresholds + CI green |
| **Data & synthetic spine** | M2 | Known-answer generator tests; embedded-gold recoverable; β=0 control present |
| **Modeling** (classifier + baselines) | M3 | Macro-F1 / per-class report; remap round-trip test; baseline ordering sane |
| **Temporal** (aggregation + shifts) | M4 | Windowed index + look-ahead-safe joins; shift-detection on known events |
| **Market correlation** | M5 | Recovers baked-in lead-lag (r≈0.44, lag≈2); β=0 → `no_correlation` |
| **Agent** | M6 | All 5 decisions fire; per-decision unit tests |
| **Eval & calibration** | M7 | ECE + reliability + risk-coverage + autoreport |
| **Deploy & UX** | M8 | API `/analyze` contract; dashboard overlay; Docker; HF Space |
| **Docs & ethics** | M9 | 10 Section-I topics; ethics/limitations/licensing; final report |

If a second contributor or grader were added, the natural cleave line is **Modeling/Eval (M3, M7)** vs **Temporal/Market/Agent (M4–M6)**, since they share only the synthetic-spine contract and the canonical label order — both of which are frozen in M2/M1.

---

## 7. Acceptance checklist (what "finished" looks like)

- [ ] Offline path runs end-to-end with **no torch, no network**, deterministically (`use_hf=False`, `price_source="synthetic"`).
- [ ] Lexicon classifier + synthetic spine hits **acc ≈ 0.93, macro-F1 ≈ 0.93**.
- [ ] Fine-tuned FinBERT beats majority / lexicon / TF-IDF / zero-shot in the expected ordering; remaps verified **by label name**.
- [ ] Agent **recovers the lead-lag** (sentiment leads returns ≈ 2 days, r ≈ 0.44) and **β=0 control → `no_correlation`**.
- [ ] All **5 decision points** (D1–D5) fire and are unit-tested.
- [ ] **ECE + temperature scaling + calibrated abstention** implemented; risk-coverage reported.
- [ ] Significance gating prevents spurious-signal reporting (Bonferroni / small-n disclosed).
- [ ] FastAPI `/analyze` + Gradio dashboard (timeline · ratios · sentiment-vs-market overlay) + Docker + HF Space live.
- [ ] **Every NC / restricted asset flagged** inline (⚠️) in repo and docs; no restricted price CSVs committed.
- [ ] Ethics page states **observational-only / not investment advice / correlation ≠ causation** prominently; VN documented as a flagged extension.

---

*This plan is subordinate to [`DESIGN_BRIEF.md`](DESIGN_BRIEF.md), which is the single source of truth for the locked stack, exact HF ids, licenses, label order, and thresholds. Where this plan and the brief disagree, the brief wins.*
