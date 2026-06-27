# Colab / H100 Guide — Financial News Sentiment + Market Correlation

End-to-end: upload to Drive → open the notebook → run cells → train → collect `report.pdf` +
`slides.pptx` + the submission bundle. The notebook auto-adapts to **H100 / A100 / L4 / T4**.

> **NOT investment advice.** Observational, historical analysis only. Financial PhraseBank is
> CC-BY-NC-SA-3.0 (non-commercial) — coursework use with citation.

## Option A — clone from GitHub (recommended)

1. Push this folder to a GitHub repo (`21_Financial_News_Sentiment`).
2. Open `notebooks/Financial_News_Sentiment_Colab_H100.ipynb` in Colab.
   **Runtime → Change runtime type → GPU** (pick H100 with Colab Pro+).
3. In **Controls**, set `GIT_URL`. Leave `CLONE_FROM_GIT = True`.
4. **Runtime → Run all.** The **ONE-BUTTON AUTOPILOT** cell does everything.

## Option B — upload the repo to Drive

1. Zip this folder, upload to `MyDrive/finsent/`, unzip so
   `MyDrive/finsent/21_Financial_News_Sentiment/src/finsent/` exists.
2. In **Controls** set `CLONE_FROM_GIT = False`. Run all.

## What the autopilot produces (in your Drive)

```
MyDrive/finsent/artifacts/
  models/<version>/                 fine-tuned FinBERT classifier (fixed 0=neg/1=neu/2=pos head)
  models/classifier/tfidf_baseline.joblib
  runs/<run>/eval.json              Accuracy/Macro-F1/ECE vs baselines + the market-correlation check
  runs/<run>/{error_analysis,quality,benchmark,tune,monitoring}/
  submission/submission-*/report.pdf
  submission/submission-*/slides.pptx
  submission/submission-*/submission_bundle.zip   <-- hand this in
```

## Controls

| Control | Meaning |
|---------|---------|
| `TRAIN_CLASSIFIER` | fine-tune FinBERT (off → TF-IDF/lexicon, still produces a report) |
| `USE_REAL_DATA` | Financial PhraseBank (CC-BY-NC-SA, coursework) vs the synthetic generator |
| `EPOCHS` | fine-tune epochs |
| `RUN_AUTOPILOT` | one-button everything vs the individual step cells |

## GPU auto-profile

| GPU | batch size | bf16 / tf32 |
|-----|-----------|-------------|
| H100 | 64 | yes |
| A100 | 48 | yes |
| L4 | 32 | yes |
| T4 | 16 | no |
| CPU | 8 | no (training skipped by autopilot) |

## Testing after training

Cell **10** loads the fine-tuned FinBERT and classifies three example headlines (positive / negative
/ neutral). Cell **9** runs `grade` (target score **1.0**) and `demo-agent` (which prints the 5
decisions + the recovered market correlation).

## Notes

- **Colab-safe install:** ML deps from `requirements_colab.txt`, then `pip install -e . --no-deps`.
- **Offline-friendly:** with no GPU the autopilot skips training and runs the TF-IDF/lexicon +
  synthetic-prices path end-to-end (still writes `report.pdf`, `slides.pptx`, and grades).
- **Market data:** `market.price_source: yfinance` + an `index_symbol` correlates with a real index
  (pulled at runtime, never committed); the synthetic price series is the default.
- **Ethics:** observational only — **not investment advice**; correlation is not causation; the
  classifier is calibrated (ECE) and the agent abstains on low-confidence articles + weak correlations.
