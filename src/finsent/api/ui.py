"""Gradio DASHBOARD for financial-news sentiment + market correlation.

Runs the agent on a (synthetic demo or pasted) batch of dated news and shows: the sentiment-index
timeline overlaid on the market index, the positive/negative/neutral mix, detected shifts, and the
significance-gated correlation verdict - with the NOT-investment-advice disclaimer. Heavy deps lazy.
"""

from __future__ import annotations

from ..config import AppConfig
from ..logging_utils import get_logger

logger = get_logger(__name__)


def _timeline_figure(index_rows, prices):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = index_rows
    dates = [r["window"] for r in rows]
    sent = [r["smoothed"] for r in rows]
    fig, ax1 = plt.subplots(figsize=(8.5, 3.6))
    ax1.plot(range(len(dates)), sent, color="#2b6cb0", label="sentiment index")
    ax1.axhline(0, color="#999", lw=0.6)
    ax1.set_ylabel("sentiment index", color="#2b6cb0")
    ax1.set_ylim(-1, 1)
    pbd = {p["date"]: p["close"] for p in prices}
    closes = [pbd.get(d) for d in dates]
    if any(c is not None for c in closes):
        ax2 = ax1.twinx()
        xs = [i for i, c in enumerate(closes) if c is not None]
        ys = [c for c in closes if c is not None]
        ax2.plot(xs, ys, color="#dd6b20", label="market index", alpha=0.8)
        ax2.set_ylabel("market index", color="#dd6b20")
    ax1.set_title("News-sentiment index vs market index (observational)")
    ax1.set_xticks([])
    fig.tight_layout()
    return fig


def build_demo(cfg: AppConfig = None, load_model: bool = True):
    import gradio as gr
    from ..agent.sentiment_agent import SentimentAgent
    from ..data import samples

    cfg = cfg or AppConfig()
    agent = SentimentAgent(cfg, load_model=load_model)

    def run(seed, beta0):
        c = AppConfig()
        c.data.seed = int(seed)
        news, prices = samples.seed_news(c, beta_override=0.0 if beta0 else None)
        out = agent.analyze(news, prices)
        fig = _timeline_figure(out_rows := _rows(agent, news), prices)
        corr = out["correlation"]
        mix = _mix(out_rows)
        summary = (f"Articles: {out['n_articles']} (confident {out['n_confident']}, abstained {out['n_abstained']}) | "
                   f"avg index {out['overall_index']:+.2f} | mix +{mix['pos']:.0%}/={mix['neu']:.0%}/-{mix['neg']:.0%} | "
                   f"{len(out['shifts'])} shift(s)\n"
                   f"Market correlation: {corr.get('interpretation', 'n/a')}\n"
                   f"status: {out['status']}")
        return fig, summary

    def _rows(agent, news):
        job = agent.run(news, save=False)
        return job.index_rows

    def _mix(rows):
        if not rows:
            return {"pos": 0, "neu": 0, "neg": 0}
        return {k: sum(r[k] for r in rows) / len(rows) for k in ("pos", "neu", "neg")}

    with gr.Blocks(title=cfg.serving.api_title) as demo:
        gr.Markdown(f"# {cfg.serving.api_title}\n"
                    "Observational sentiment of **financial news** aggregated over time and overlaid on the "
                    "market index. **Not investment advice — correlation is not causation.**")
        with gr.Row():
            seed = gr.Slider(0, 9999, value=42, step=1, label="Synthetic scenario seed")
            beta0 = gr.Checkbox(value=False, label="Control: no sentiment-market link (beta=0)")
        btn = gr.Button("Analyse", variant="primary")
        plot = gr.Plot(label="Sentiment vs market")
        summary = gr.Textbox(label="Summary", lines=4)
        btn.click(run, inputs=[seed, beta0], outputs=[plot, summary])
        gr.Markdown("_Low-confidence articles are excluded; weak correlations are not reported._")
    return demo


def launch(cfg: AppConfig = None, share: bool = False, **kwargs):
    build_demo(cfg).launch(share=share, **kwargs)


__all__ = ["build_demo", "launch"]
