"""NVIDIA NIM API client using OpenAI-compatible interface."""
from __future__ import annotations

from resmem.config import settings


def _get_client():
    """Lazily import and create an OpenAI client pointed at NIM."""
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError(
            "The 'openai' package is required for NIM LLM support. "
            "Install it with: pip install resmem[llm]"
        )

    if not settings.nim_api_key:
        raise ValueError(
            "RESMEM_NIM_API_KEY environment variable is required for LLM mode. "
            "Get an API key from https://build.nvidia.com"
        )

    return OpenAI(
        base_url=settings.nim_base_url,
        api_key=settings.nim_api_key,
    )


def chat(system_prompt: str, user_prompt: str) -> str:
    """Send a chat completion request to NVIDIA NIM.

    Returns the assistant message content.
    """
    client = _get_client()
    response = client.chat.completions.create(
        model=settings.nim_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=settings.nim_temperature,
        max_tokens=settings.nim_max_tokens,
    )
    return response.choices[0].message.content
