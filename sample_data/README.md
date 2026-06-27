# Sample data — Financial News Sentiment + Market Correlation

This system needs **no downloaded data to run**: the synthetic generator
(`finsent.data.synth_news`) produces dated financial headlines with an **embedded gold sentiment
label** (built from `finsent.data.lexicon`) plus a **correlated price series** (returns driven by the
lagged sentiment index), and the lexicon / TF-IDF classifier reads them back — so the whole pipeline
(classify → aggregate → correlate → agent → eval) runs offline with no torch / network.

- [`sample_news.json`](sample_news.json) — a few example dated headlines for `POST /analyze` (one
  positive, one negative, one neutral), plus a note on the β=0 control.

Run the agent on a synthetic batch:

```bash
finsent analyze --fast            # real sentiment->price signal -> reports the lead-lag correlation
finsent analyze --fast --control  # beta=0 control -> correctly reports NO correlation
```

To train on the **real** corpus, set `data.use_hf: true` — it uses **Financial PhraseBank**
(`takala/financial_phrasebank`, `sentences_allagree`), which is **CC-BY-NC-SA-3.0 (NON-COMMERCIAL)**:
usable for coursework with citation, not shippable commercially. See
[`docs/data_card.md`](../docs/data_card.md). Market prices (yfinance/Stooq/FRED/vnstock) are pulled at
runtime, never committed.

> Observational only — **not investment advice**.
