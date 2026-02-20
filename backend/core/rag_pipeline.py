"""
LLM "thinking" layer for CLARA. Groq async client, no vector DB for MVP.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from groq import AsyncGroq

logger = logging.getLogger(__name__)

# Session language code -> human-readable name for "Respond in <language>."
SESSION_LANGUAGE_NAMES: dict[str, str] = {
    "en": "English",
    "hi": "Hindi",
    "kn": "Kannada",
    "ta": "Tamil",
    "te": "Telugu",
    "ml": "Malayalam",
}

# Fallback when Groq fails (in English; extend with localized strings if needed)
FALLBACK_MESSAGE_EN = "I'm having trouble right now. Please try again or ask the front desk."

SYSTEM_PROMPT_BASE = "You are CLARA, a college receptionist. Keep answers under 2 sentences."
GROQ_MODEL_DEFAULT = "llama-3-8b-8192"
GROQ_MAX_TOKENS = 150
GROQ_TEMPERATURE = 0.3
GROQ_TIMEOUT_SECONDS = 15


class Brain:
    """LLM layer: Groq async client for user query -> response in session language."""

    def __init__(self, config: Any) -> None:
        self.client = AsyncGroq(api_key=getattr(config, "GROQ_API_KEY", ""))
        self.model = getattr(config, "RAG_MODEL", GROQ_MODEL_DEFAULT)

    async def think(self, user_query: str, session_language: str) -> str:
        """Return assistant reply in session language; fallback message on error/timeout."""
        lang_name = SESSION_LANGUAGE_NAMES.get(session_language, "English")
        system_content = f"{SYSTEM_PROMPT_BASE} Respond in {lang_name}."

        try:
            response = await asyncio.wait_for(
                self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_content},
                        {"role": "user", "content": user_query},
                    ],
                    max_tokens=GROQ_MAX_TOKENS,
                    temperature=GROQ_TEMPERATURE,
                ),
                timeout=GROQ_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError:
            logger.warning("Groq request timed out")
            return FALLBACK_MESSAGE_EN
        except Exception as e:
            logger.warning("Groq request failed: %s", e)
            return FALLBACK_MESSAGE_EN

        if not response or not response.choices:
            return FALLBACK_MESSAGE_EN
        content = response.choices[0].message.content
        return (content or "").strip() or FALLBACK_MESSAGE_EN
