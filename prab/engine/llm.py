\
from __future__ import annotations

from typing import Optional
import os

# OpenAI official Python SDK (v1+). Uses Responses API.
# We purposely do not set temperature (determinism handled by rules + constrained formatting).
try:
    from openai import OpenAI
except Exception:  # pragma: no cover
    OpenAI = None  # type: ignore


def call_llm_text(prompt: str, system: str, api_key: str) -> Optional[str]:
    """
    Returns plain text output from OpenAI Responses API.
    Any exceptions are raised to be handled by the Streamlit UI layer.
    """
    if OpenAI is None:
        raise RuntimeError("openai package not available. Please install requirements.txt.")

    if not api_key:
        raise RuntimeError("OpenAI API key not provided.")

    client = OpenAI(api_key=api_key)

    # Responses API (preferred). We include both system + user messages.
    # NOTE: model name intentionally fixed to gpt-5 as per project spec.
    try:
        resp = client.responses.create(
            model="gpt-5",
            input=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        )
        # The SDK exposes .output_text for convenience in modern versions.
        text = getattr(resp, "output_text", None)
        if text:
            return text

        # Fallback: try to collect text from output blocks.
        out_parts = []
        for item in getattr(resp, "output", []) or []:
            for c in getattr(item, "content", []) or []:
                if getattr(c, "type", "") == "output_text" and getattr(c, "text", None):
                    out_parts.append(c.text)
        return "\n".join(out_parts).strip() or None

    except Exception as e:
        # If a user installs an older SDK without Responses, offer a best-effort fallback.
        # (Still keeps project runnable without changing code.)
        try:
            chat = client.chat.completions.create(
                model="gpt-5",
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
            )
            return chat.choices[0].message.content
        except Exception:
            raise e
