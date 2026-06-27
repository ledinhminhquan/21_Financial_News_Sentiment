# Deployment — Financial News Sentiment + Market Correlation (`finsent`)

Three ways to serve the system. It classifies financial-news sentiment, aggregates it into a
sentiment-index time series, detects shifts, and reports a **significance-gated** correlation with a
stock-index return series.

> ⚠️ **Observational only.** Every response carries a disclaimer: this is **NOT investment advice, a
> prediction, or a trading signal**, and a sentiment-return correlation does **not** imply causation.

## 1. Local (FastAPI + Gradio dashboard)

```bash
pip install -e ".[api,report]"
finsent serve --ui          # API at :8000, dashboard at :8000/ui
```

```bash
curl -s localhost:8000/healthz
# analyse a synthetic demo batch:
curl -s -X POST localhost:8000/analyze -H 'content-type: application/json' -d '{"seed_demo": true}'
# analyse your own dated news:
curl -s -X POST localhost:8000/analyze -H 'content-type: application/json' \
  -d '{"news":[{"date":"2023-03-15","text":"TechCorp shares surge as earnings beat estimates"}, ...]}'
```

Response (abridged):

```json
{
  "n_articles": 1080, "n_confident": 1080, "n_abstained": 0, "overall_index": 0.05,
  "n_windows": 180, "shifts": [...],
  "correlation": {"contemporaneous": {"r": 0.40, "p": 0.0, "significant": true},
                  "lead_lag": {"best_lag": 2, "best_r": 0.44}, "interpretation": "News sentiment appears to LEAD index returns by ~2 day(s)..."},
  "status": "completed", "classifier": "finbert",
  "disclaimer": "Observational ... NOT investment advice ..."
}
```

## 2. Docker

```bash
docker compose up --build
```

## 3. Hugging Face Space (Gradio dashboard)

Point a Gradio Space at [`app/app.py`](../app/app.py). Set `FINSENT_LOAD_MODEL=0` to force the
offline TF-IDF/lexicon path on CPU-only Spaces.

## Environment variables

| Var | Purpose |
|-----|---------|
| `FINSENT_ARTIFACTS_DIR` | root for models / runs / logs |
| `FINSENT_MODEL_DIR` | trained classifier location |
| `FINSENT_USE_HF` | `1` to use Financial PhraseBank (CC-BY-NC-SA, coursework) instead of synthetic |
| `FINSENT_INFER_CONFIG` | path to a YAML config the server loads |
| `HF_HOME` | Hugging Face cache |
| `FINSENT_LLM_API_KEY` | only if the optional LLM brain is enabled (off by default) |

## Notes

- **CPU vs GPU:** the lexicon / TF-IDF classifier runs on CPU; the FinBERT transformer uses a GPU when
  `torch` with CUDA is present, else falls back to the offline path.
- **Market data** (yfinance / synthetic) is pulled at runtime and never redistributed.
- **Privacy:** only aggregate metrics are logged (no raw query retention by default); the LLM brain is off.
