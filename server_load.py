"""How much the server of the open models is slowed down by its load.

Ollama does not tell how busy the GPU is. A very short request is timed instead: it waits in the same queue as the others,
and it is slower when somebody else uses the GPU. It runs only while somebody looks, at most once every EVERY seconds."""
import asyncio
import time
from datetime import datetime, timezone

import httpx

from llm_provider import OLLAMA_FAST_MODEL, OLLAMA_MODEL, ollama_url

EVERY = 20
# Longer than this is the worst state anyway
TIMEOUT = 12
# Models to time, and how many seconds they work on the request on a free server
NORMAL = {OLLAMA_FAST_MODEL: 0.12, OLLAMA_MODEL: 0.12}
# Seconds of a typical answer: how much a wait in the queue matters
TYPICAL = 8

_lock = asyncio.Lock()
_last = {"time": None, "load": None}


def seconds_left(expires_at):
    """How long Ollama keeps the model in memory. The check must not extend it, or it would occupy a shared GPU."""
    expires = datetime.fromisoformat(expires_at[:19] + "+00:00")
    return max(1, int((expires - datetime.now(timezone.utc)).total_seconds()))


def describe(waited, worked, normal):
    """slowdown: how many times longer than usual a typical answer takes. load: from 0 to 100, for the gauge."""
    slowdown = max(1.0, worked / normal) + max(0.0, waited) / TYPICAL
    load = round(100 * (1 - 1 / slowdown))
    return {"state": "free" if slowdown < 1.4 else "busy" if slowdown < 2.5 else "overloaded",
            "load": load, "slowdown": round(slowdown, 1)}


async def measure():
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(TIMEOUT, connect=5), trust_env=False) as client:
            response = await client.get(ollama_url("/api/ps"))
            response.raise_for_status()
            loaded = {item["name"]: item for item in response.json().get("models", [])}
            model = next((name for name in NORMAL if name in loaded), None)
            if not model:
                # Loading a model only to time it would take the GPU from others
                return {"state": "idle", "load": 0, "slowdown": None}
            start = time.monotonic()
            try:
                response = await client.post(ollama_url("/api/chat"), json={
                    "model": model, "messages": [{"role": "user", "content": "Count from one to ten."}],
                    "stream": False, "think": False, "keep_alive": seconds_left(loaded[model]["expires_at"]),
                    "options": {"temperature": 0, "num_predict": 8}})
                response.raise_for_status()
            except httpx.ReadTimeout:
                return describe(2 * TIMEOUT, 0, NORMAL[model])
            result = response.json()
            worked = (result["prompt_eval_duration"] + result["eval_duration"]) / 1e9
            return describe(time.monotonic() - start - worked, worked, NORMAL[model])
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return {"state": "unavailable", "load": None, "slowdown": None}


async def current_load():
    """The last measure, or a new one if it is old. Requests that arrive together share it."""
    async with _lock:
        if _last["time"] is None or time.monotonic() - _last["time"] > EVERY:
            _last["load"] = await measure()
            _last["time"] = time.monotonic()
        return _last["load"]
