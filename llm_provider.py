"""Chat and retrieval embeddings.

The provider is "open" (open models on Ollama) or "openai". Each request uses one for both, never a mix."""
import json
import os

import httpx
import jsonschema
from openai import AsyncOpenAI


OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
OLLAMA_EMBEDDING_MODEL = "qwen3-embedding:0.6b"
OLLAMA_MODEL = "qwen3.5:35b"
# For requests that run by themselves while the user works
OLLAMA_FAST_MODEL = "qwen3.5:9b"
# Qwen3 embeddings expect an instruction on queries, and none on documents.
QUERY_INSTRUCTION = (
    "Instruct: Given a request about a LinkML schema, retrieve relevant schema examples\nQuery: ")


class OpenModelError(Exception):
    """An open model failed. The message is safe for the browser."""


def ollama_url(path):
    return os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11435").rstrip("/") + path


def collection_for(name, *, provider):
    """Vectors of different models are not comparable, so each model has its own collections."""
    model = OPENAI_EMBEDDING_MODEL if provider == "openai" else OLLAMA_EMBEDDING_MODEL
    return f"{name}-{model.replace(':', '-')}"


async def embed(texts, *, provider, query=False):
    if provider == "openai":
        async with AsyncOpenAI(api_key=os.environ.get("OPENAI_API_KEY")) as client:
            response = await client.embeddings.create(model=OPENAI_EMBEDDING_MODEL, input=texts)
            return [item.embedding for item in response.data]

    payload = {
        "model": OLLAMA_EMBEDDING_MODEL,
        "input": [QUERY_INSTRUCTION + text for text in texts] if query else texts,
        "options": {"num_ctx": 8192},
    }
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(120, connect=5), trust_env=False) as client:
            response = await client.post(ollama_url("/api/embed"), json=payload)
            response.raise_for_status()
            embeddings = response.json()["embeddings"]
        if len(embeddings) != len(texts):
            raise ValueError("Incomplete response")
        return embeddings
    except httpx.HTTPError as exc:
        raise OpenModelError(
            f"Embedding model unavailable. Check the Ollama connection and {OLLAMA_EMBEDDING_MODEL} on spike.") from exc
    except (ValueError, KeyError, TypeError) as exc:
        raise OpenModelError("The embedding model returned an invalid response.") from exc


async def complete(params, *, provider, fast=False):
    if provider == "openai":
        async with AsyncOpenAI(api_key=os.environ.get("OPENAI_API_KEY")) as client:
            response = await client.chat.completions.create(**params)
            return response.choices[0].message.content

    schema = params.get("response_format", {}).get("json_schema", {}).get("schema")
    payload = {
        "model": OLLAMA_FAST_MODEL if fast else OLLAMA_MODEL,
        "messages": params["messages"],
        "stream": False,
        "think": False,
        "options": {"temperature": 0},
    }
    if schema:
        payload["format"] = schema
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(300, connect=5), trust_env=False) as client:
            response = await client.post(ollama_url("/api/chat"), json=payload)
            response.raise_for_status()
            result = response.json()
        content = result["message"]["content"]
        if not isinstance(content, str) or not content.strip() or result.get("done_reason") == "length":
            raise ValueError("Incomplete response")
        if schema:
            jsonschema.validate(json.loads(content), schema)
        return content
    except httpx.HTTPError as exc:
        raise OpenModelError("Qwen unavailable. Check the Ollama connection and model on spike.") from exc
    except (ValueError, KeyError, TypeError, jsonschema.ValidationError) as exc:
        raise OpenModelError("Qwen returned an incomplete or invalid response.") from exc
