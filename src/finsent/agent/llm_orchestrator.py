"""Optional LLM brain (anthropic), with rule fallback.

Advisory only: may add a one-sentence natural-language gloss of the sentiment/correlation result.
Disabled by default; validates its own output and on any problem the caller keeps the rule result.
The default deployment makes zero paid API calls and is fully deterministic. **Never changes the
sentiment labels, the index, or the correlation verdict, and never gives investment advice.**
"""

from __future__ import annotations

import os
from typing import Optional

from ..config import AgentConfig
from ..logging_utils import get_logger

logger = get_logger(__name__)


class LLMBrain:
    def __init__(self, cfg: AgentConfig):
        self.cfg = cfg
        self._client = None
        self._tried = False

    def available(self) -> bool:
        return bool(self.cfg.llm_fallback_enabled and os.environ.get(self.cfg.llm_api_key_env))

    def _get_client(self):
        if self._tried:
            return self._client
        self._tried = True
        try:
            import anthropic
            key = os.environ.get(self.cfg.llm_api_key_env)
            self._client = anthropic.Anthropic(api_key=key) if key else None
        except Exception as exc:
            logger.info("anthropic client unavailable (%s)", exc)
            self._client = None
        return self._client

    def note(self, overall_index: float, n_shifts: int, correlation_interp: str) -> Optional[str]:
        if not self.available():
            return None
        client = self._get_client()
        if client is None:
            return None
        prompt = (f"A financial-news sentiment analysis found an average sentiment index of "
                  f"{overall_index:+.2f} (-1 to +1), {n_shifts} sentiment shift(s), and this market "
                  f"correlation: '{correlation_interp}'. In ONE neutral, descriptive sentence, summarize "
                  f"the media tone for a reader. Do NOT give investment advice or predictions.")
        try:
            msg = client.messages.create(model=self.cfg.llm_model, max_tokens=80, temperature=0.0,
                                         messages=[{"role": "user", "content": prompt}])
            return ("".join(getattr(b, "text", "") for b in msg.content).strip()) or None
        except Exception as exc:
            logger.info("LLM note failed (%s)", exc)
            return None


__all__ = ["LLMBrain"]
