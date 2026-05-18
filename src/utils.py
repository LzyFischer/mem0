"""Shared helpers for the mem0/LOCOMO eval."""
from __future__ import annotations

import json
import os
import re
from typing import Any

# `mem0` and `openai` are imported lazily inside the functions that use them
# so that data-loading helpers (load_locomo, iter_sessions, filter_qa) remain
# usable without a GPU env or mem0 installed.


# -----------------------------------------------------------------------------
# vLLM / OpenAI client
# -----------------------------------------------------------------------------
def get_openai_client():
    """OpenAI-compatible client pointing at the local vLLM server."""
    from openai import OpenAI
    base_url = os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1")
    api_key = os.environ.get("VLLM_API_KEY", "EMPTY")  # vLLM ignores the value
    return OpenAI(base_url=base_url, api_key=api_key)


def get_model_name() -> str:
    return os.environ.get("VLLM_MODEL_NAME", "qwen2.5-3b-instruct")


# -----------------------------------------------------------------------------
# mem0 config
# -----------------------------------------------------------------------------
def build_mem0(collection_name: str):
    """Build a Memory instance using vLLM for the LLM and HF for embeddings.

    A fresh Qdrant collection is used per conversation so memories don't leak
    across conversations.
    """
    from mem0 import Memory  # lazy import
    base_url = os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1")
    api_key = os.environ.get("VLLM_API_KEY", "EMPTY")
    model_name = get_model_name()

    embedding_model = os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    # bge-small-en-v1.5 is 384-dim. Switch this if you change the model.
    embedding_dims = int(os.environ.get("EMBED_DIMS", "384"))

    qdrant_path = os.environ.get("QDRANT_PATH", "./qdrant_data")

    config: dict[str, Any] = {
        "llm": {
            "provider": "openai",
            "config": {
                "model": model_name,
                "temperature": 0.0,
                "max_tokens": 1024,
                "openai_base_url": base_url,
                "api_key": api_key,
            },
        },
        "embedder": {
            "provider": "huggingface",
            "config": {
                "model": embedding_model,
                "embedding_dims": embedding_dims,
            },
        },
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": collection_name,
                "path": qdrant_path,
                "embedding_model_dims": embedding_dims,
                "on_disk": True,
            },
        },
        "version": "v1.1",
    }
    return Memory.from_config(config)


# -----------------------------------------------------------------------------
# LOCOMO loader
# -----------------------------------------------------------------------------
def load_locomo(path: str) -> list[dict]:
    """Load the locomo10.json file. Returns a list of 10 conversations."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        # Some mirrors wrap it; unwrap if needed
        if "data" in data:
            data = data["data"]
    assert isinstance(data, list), "Unexpected LOCOMO format"
    return data


def iter_sessions(conversation: dict):
    """Yield (session_idx, datetime_str, turns) in chronological order."""
    conv = conversation["conversation"]
    session_keys = sorted(
        (k for k in conv.keys() if re.fullmatch(r"session_\d+", k)),
        key=lambda k: int(k.split("_")[1]),
    )
    for sk in session_keys:
        idx = int(sk.split("_")[1])
        dt_key = f"{sk}_date_time"
        datetime_str = conv.get(dt_key, "")
        turns = conv[sk]
        yield idx, datetime_str, turns


def filter_qa(qa_items: list[dict]) -> list[dict]:
    """Drop adversarial (category 5) — standard LOCOMO eval practice."""
    out = []
    for q in qa_items:
        cat = q.get("category")
        if cat == 5:
            continue
        out.append(q)
    return out


# -----------------------------------------------------------------------------
# Misc
# -----------------------------------------------------------------------------
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_json(obj: Any, path: str) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)
