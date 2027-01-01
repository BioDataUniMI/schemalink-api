"""Extraction quota, history, and forwarding to the SchemaLink engine."""
import json
import logging
import os
from datetime import datetime, timedelta
from typing import Optional

import httpx
from fastapi import APIRouter
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from sqlalchemy import text

import models
from dependencies import db_dependency, local_tz

router = APIRouter()


# Extraction quota per plan (separate from intelligent requests)
EXTRACTION_LIMITS = {
    "trial":    25,
    "silver":   100,
    "gold":     250,
    "platinum": None,  # unlimited
    "admin":    None,
}

# The first one is the default
EXTRACTION_MODELS = ("qwen3.5:35b", "qwen3.5:9b")


class CanExtractRequest(BaseModel):
    username: str
    count: int = 1  # number of LLM calls about to be made


class UserMadeExtractionInput(BaseModel):
    username: str
    count: int = 1


class SaveExtractionRequest(BaseModel):
    username: str
    title: Optional[str] = None
    schema_yaml: Optional[str] = None
    input_text: Optional[str] = None
    result_json: Optional[str] = None   # JSON string
    call_count: Optional[int] = None
    extraction_status: Optional[str] = "success"


class ExtractionHistoryRequest(BaseModel):
    username: str


class DeleteExtractionRequest(BaseModel):
    username: str
    date: str   # ISO string


class ExtractRequest(BaseModel):
    username: str
    schema: str
    text: str
    add_dependencies: bool = True
    ground_mode: str = "exact"
    model: str = EXTRACTION_MODELS[0]


class ExtractStreamRequest(BaseModel):
    username: str
    schema: str
    text: str
    add_dependencies: bool = True
    add_guidelines: bool = True
    ground_mode: str = "exact"
    model: str = EXTRACTION_MODELS[0]


def active_quota(db, username):
    """(policy name, maximum number of calls or None, calls made) for the active subscription, or None."""
    subscription = db.execute(
        text("""
        SELECT startDate, policyName
        FROM UserSubscribesPolicy
        WHERE username = :username
        AND startDate <= :now
        AND endDate >= :now
        AND status = 'active'
        ORDER BY startDate DESC
        LIMIT 1
        """),
        {"username": username, "now": datetime.now(local_tz)}
    ).fetchone()
    if not subscription:
        return None
    start_date, policy = subscription[0], subscription[1].lower()
    limit = EXTRACTION_LIMITS.get(policy)
    used = 0 if limit is None else db.query(models.UserMadeExtraction).filter(
        models.UserMadeExtraction.username == username,
        models.UserMadeExtraction.date >= start_date,
    ).count()
    return policy, limit, used


def denied(db, username):
    """Error response if the user cannot start an extraction, or None."""
    if not username:
        return JSONResponse(status_code=401, content={"error": "You must be logged in to use extractions."})
    if username == "schemalink":
        return None
    quota = active_quota(db, username)
    if not quota:
        return JSONResponse(status_code=403, content={"error": "No active subscription policy."})
    _, limit, used = quota
    if limit is not None and used >= limit:
        return JSONResponse(status_code=403, content={"error": f"You have used all the extraction credits ({limit}) of your plan."})
    return None


async def unavailable(model):
    """Error response if the extraction cannot use this model, or None.

    Older engines silently answer with a paid GPT model when they do not know
    the requested one, so ask the engine before sending the text.
    """
    if model not in EXTRACTION_MODELS:
        return JSONResponse(status_code=400, content={"error": "This model is no longer available. Reload the page and try again."})
    engine = os.getenv("SCHEMALINK_ENGINE_URL", "").split("/api/")[0]
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.get(f"{engine}/api/list-models")
        response.raise_for_status()
        available = response.json().get("available_models", {})
    except (httpx.HTTPError, httpx.InvalidURL, ValueError) as exc:
        logging.warning("Extraction engine unreachable: %s", exc)
        return JSONResponse(status_code=502, content={"error": "The extraction engine is unreachable. Try again later."})
    if model not in available:
        return JSONResponse(status_code=503, content={"error": f"The extraction engine does not support {model} yet."})
    return None


def add_calls(db, username, count):
    """Count calls to the model against the quota. The date is part of the key, so each one gets its own."""
    now = datetime.now(local_tz)
    for i in range(max(1, count)):
        db.add(models.UserMadeExtraction(username=username, date=now + timedelta(microseconds=i)))
    db.commit()


@router.post("/api/canExtract/")
async def can_extract(request_data: CanExtractRequest, db: db_dependency):
    username = request_data.username

    if not username:
        return JSONResponse(content={"allowed": False, "reason": "You must register to use extractions."})

    if username == "schemalink":
        return JSONResponse(content={"allowed": True})

    quota = active_quota(db, username)
    if not quota:
        return JSONResponse(content={"allowed": False, "reason": "No active subscription policy."})

    policy_name, max_extractions, extraction_count = quota
    if max_extractions is None:
        return JSONResponse(content={"allowed": True, "policy": policy_name})

    remaining = max_extractions - extraction_count
    if remaining <= 0:
        return JSONResponse(content={"allowed": False, "reason": f"You have used all the extraction credits ({max_extractions}) of your plan."})

    if request_data.count > remaining:
        return JSONResponse(content={"allowed": False, "reason": f"This extraction requires {request_data.count} extraction credits but you only have {remaining} remaining on your plan."})

    return JSONResponse(content={"allowed": True, "policy": policy_name, "remaining": remaining})


@router.post("/api/extract-operation/")
async def log_extraction(operation: UserMadeExtractionInput, db: db_dependency):
    try:
        add_calls(db, operation.username, operation.count)
        return {"message": f"{operation.count} extraction call(s) logged."}
    except Exception as e:
        print(f"Error logging extraction: {e}")
        return JSONResponse(status_code=500, content={"message": "Internal server error"})


@router.post("/api/extractions/save/")
async def save_extraction(request: SaveExtractionRequest, db: db_dependency):
    """Save a rich extraction record (schema + text + result) for history."""
    try:
        now = datetime.now(local_tz)
        record = models.UserMadeExtraction(
            username=request.username,
            date=now,
            title=request.title,
            schema_yaml=request.schema_yaml,
            input_text=request.input_text,
            result_json=request.result_json,
            call_count=request.call_count,
            extraction_status=request.extraction_status or "success",
        )
        db.add(record)
        db.commit()
        return {"message": "Extraction saved.", "date": now.isoformat()}
    except Exception as e:
        print(f"Error saving extraction history: {e}")
        return JSONResponse(status_code=500, content={"message": "Internal server error"})


@router.post("/api/extractions/")
async def get_extractions(request: ExtractionHistoryRequest, db: db_dependency):
    """Return the extraction history for the given user (most recent first)."""
    try:
        rows = (
            db.query(models.UserMadeExtraction)
            .filter(models.UserMadeExtraction.username == request.username)
            .order_by(models.UserMadeExtraction.date.desc())
            .limit(100)
            .all()
        )
        result = []
        for r in rows:
            result.append({
                "date": r.date.isoformat() if r.date else None,
                "title": r.title,
                "schema_yaml": r.schema_yaml,
                "input_text": r.input_text,
                "result_json": r.result_json,
                "call_count": r.call_count,
                "extraction_status": r.extraction_status,
            })
        return result
    except Exception as e:
        print(f"Error fetching extraction history: {e}")
        return JSONResponse(status_code=500, content={"message": "Internal server error"})


@router.post("/api/extractions/delete/")
async def delete_extraction(request: DeleteExtractionRequest, db: db_dependency):
    """Delete a single extraction record by username + date."""
    try:
        dt = datetime.fromisoformat(request.date)
        deleted = (
            db.query(models.UserMadeExtraction)
            .filter(
                models.UserMadeExtraction.username == request.username,
                models.UserMadeExtraction.date == dt,
            )
            .delete()
        )
        db.commit()
        if deleted:
            return {"message": "Deleted."}
        return JSONResponse(status_code=404, content={"message": "Record not found."})
    except Exception as e:
        print(f"Error deleting extraction: {e}")
        return JSONResponse(status_code=500, content={"message": "Internal server error"})


@router.post("/api/extract/")
async def extract(request: ExtractRequest, db: db_dependency):
    username = request.username

    if error := denied(db, username) or await unavailable(request.model):
        return error

    # Forward to the SchemaLink engine
    engine_url = os.getenv("SCHEMALINK_ENGINE_URL")
    if not engine_url:
        return JSONResponse(status_code=500, content={"error": "Engine URL not configured."})

    try:
        async with httpx.AsyncClient(timeout=300.0) as client:
            engine_resp = await client.post(engine_url, json={
                "schema": request.schema,
                "text": request.text,
                "add_dependencies": request.add_dependencies,
                "ground_mode": request.ground_mode,
                "model": request.model,
            })
        data = engine_resp.json()
    except Exception as e:
        return JSONResponse(status_code=502, content={"error": f"Engine unreachable: {str(e)}"})

    if engine_resp.status_code != 200 or data.get("error"):
        return JSONResponse(status_code=engine_resp.status_code, content=data)

    # Log actual API calls used (one per processed class)
    processed_classes = set(list(data.get("responses", {}).keys()) + list(data.get("trace", {}).keys()))
    api_call_count = max(1, len(processed_classes))

    try:
        add_calls(db, username, api_call_count)
    except Exception as e:
        print(f"Warning: could not log extractions: {e}")

    return JSONResponse(content=data)


@router.post("/api/extract/stream/")
async def extract_stream(request: ExtractStreamRequest, db: db_dependency):
    """Proxy SSE streaming extraction to the SchemaLink engine v2 endpoint."""
    username = request.username

    if error := denied(db, username) or await unavailable(request.model):
        return error

    engine_url = os.getenv("SCHEMALINK_ENGINE_URL", "").replace("/v1/extract", "/v2/extract")
    if not engine_url:
        return JSONResponse(status_code=500, content={"error": "Engine URL not configured."})

    logged = False

    async def stream_from_engine():
        nonlocal logged
        try:
            async with httpx.AsyncClient(timeout=600.0) as client:
                async with client.stream("POST", engine_url, json={
                    "schema": request.schema,
                    "text": request.text,
                    "add_dependencies": request.add_dependencies,
                    "add_guidelines": request.add_guidelines,
                    "ground_mode": request.ground_mode,
                    "model": request.model,
                }) as resp:
                    async for chunk in resp.aiter_text():
                        yield chunk
                        # When we receive the "done" event, log extractions
                        if "\"type\": \"done\"" in chunk and not logged:
                            try:
                                for raw_line in chunk.split('\n'):
                                    if not raw_line.startswith('data:'):
                                        continue
                                    payload = json.loads(raw_line[5:].strip())
                                    if payload.get("type") == "done":
                                        trace = payload.get("trace", {})
                                        responses = payload.get("responses", {})
                                        processed = set(list(trace.keys()) + list(responses.keys()))
                                        add_calls(db, username, len(processed))
                                        logged = True
                            except Exception:
                                pass
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(
        stream_from_engine(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
