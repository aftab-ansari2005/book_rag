"""Shared hosted JSON-constrained LLM helper (supports Gemini REST and OpenAI-compatible APIs)."""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

import httpx

from src.config import settings


def call_hosted_json(
    system_prompt: str,
    user_prompt: str,
    response_schema: Optional[Dict[str, Any]] = None,
    timeout: float = 30.0,
) -> Dict[str, Any]:
    """Call the configured hosted LLM API and parse a JSON object response."""
    if not settings.llm_api_key:
        raise RuntimeError("LLM_API_KEY is not configured.")

    base = settings.llm_base_url.strip()
    if ":generateContent" in base or (
        "generativelanguage.googleapis.com" in base and "/openai" not in base
    ):
        url = base if base.endswith(":generateContent") else f"{base.rstrip('/')}/models/{settings.llm_model}:generateContent"
        gen_cfg: Dict[str, Any] = {
            "temperature": settings.llm_temperature,
            "responseMimeType": "application/json",
        }
        if response_schema is not None:
            gen_cfg["responseJsonSchema"] = response_schema

        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": gen_cfg,
        }
        resp = httpx.post(
            url,
            headers={
                "x-goog-api-key": settings.llm_api_key,
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        return json.loads(text)

    from openai import OpenAI

    client = OpenAI(api_key=settings.llm_api_key, base_url=base)
    resp = client.chat.completions.create(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        seed=42,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    content = resp.choices[0].message.content or "{}"
    return json.loads(content)
