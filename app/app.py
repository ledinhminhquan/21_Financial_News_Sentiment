"""Hugging Face Space / standalone entrypoint for the Financial Sentiment dashboard.

Launches the Gradio dashboard: pick a scenario -> the agent classifies financial-news sentiment,
aggregates it over time, and overlays it on the market index with a significance-gated correlation.
Runs offline (TF-IDF/lexicon + synthetic prices) when torch is absent. NOT investment advice.
"""

from __future__ import annotations

import os

from finsent.api.ui import build_demo
from finsent.config import AppConfig

if __name__ == "__main__":
    cfg = AppConfig()
    load_model = os.environ.get("FINSENT_LOAD_MODEL", "1") not in ("0", "false", "False")
    demo = build_demo(cfg, load_model=load_model)
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")))
