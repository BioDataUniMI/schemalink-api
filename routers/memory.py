"""Memory of the schemas: the last results of the monitor and the decisions of the user.

The user always comes from the signed cookie, never from the body of the request."""
import json
from datetime import datetime
from typing import Annotated, Literal, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import text

from dependencies import active_user, db_dependency, local_tz
from models import SchemaDecision, SchemaMemory

router = APIRouter(prefix="/api/memory")

MAX_SCHEMAS = 500     # for each user
MAX_DECISIONS = 500   # for each schema: the oldest ones are forgotten
MAX_RESULTS = 500_000  # characters

Fingerprint = Annotated[str, Field(pattern=r"^[0-9a-f]{14,64}$")]


class SchemaRequest(BaseModel):
    schema_id: str = Field(min_length=1, max_length=100)


class MemoryUpdate(SchemaRequest):
    """Only the fields that are present change."""
    name: Optional[str] = Field(None, max_length=300)
    results: Optional[dict] = None


class Decision(SchemaRequest):
    problem: Fingerprint
    issue: str = Field(max_length=50)
    subject: str = Field(max_length=500)
    message: str = Field(max_length=1000)
    operation: Optional[str] = Field(None, max_length=50)
    outcome: Literal["accepted", "rejected", "ignored"]
    reason: Optional[str] = Field(None, max_length=500)


class UndoRequest(SchemaRequest):
    problem: Fingerprint


def decisions_of(db, username, schema_id):
    return db.query(SchemaDecision).filter_by(username=username, schema_id=schema_id)


def ensure_memory(db, username, schema_id):
    """The memory of this schema, created if needed."""
    key = {"username": username, "schema_id": schema_id}
    if db.get(SchemaMemory, key) is None:
        if db.query(SchemaMemory).filter_by(username=username).count() >= MAX_SCHEMAS:
            raise HTTPException(409, "You reached the maximum number of schemas with a memory. Delete one to continue.")
        # Two requests of the same page can arrive together
        db.execute(text("INSERT INTO schemamemory (username, schema_id, updated) VALUES (:username, :schema_id, :now) "
                        "ON CONFLICT DO NOTHING"), {**key, "now": datetime.now(local_tz)})
    memory = db.get(SchemaMemory, key)
    memory.updated = datetime.now(local_tz)
    return memory


@router.post("/load/")
def load(body: SchemaRequest, username: active_user, db: db_dependency):
    memory = db.get(SchemaMemory, {"username": username, "schema_id": body.schema_id})
    decisions = decisions_of(db, username, body.schema_id).order_by(SchemaDecision.date.desc()).all()
    return {
        "username": username,
        "results": json.loads(memory.results) if memory and memory.results else None,
        "decisions": [{
            "problem": item.problem, "issue": item.issue, "subject": item.subject, "message": item.message,
            "operation": item.operation, "outcome": item.outcome, "reason": item.reason, "date": item.date.isoformat(),
        } for item in decisions],
    }


@router.post("/save/")
def save(body: MemoryUpdate, username: active_user, db: db_dependency):
    changes = body.model_dump(exclude_unset=True, exclude={"schema_id"})
    if changes.get("results") is not None:
        changes["results"] = json.dumps(changes["results"], ensure_ascii=False)
    if len(changes.get("results") or "") > MAX_RESULTS:
        raise HTTPException(413, "The results of the monitor are too long to be saved.")
    memory = ensure_memory(db, username, body.schema_id)
    for field, value in changes.items():
        setattr(memory, field, value)
    db.commit()
    return {"saved": True}


@router.post("/decide/")
def decide(body: Decision, username: active_user, db: db_dependency):
    """Remember a decision. A new one about the same problem replaces the previous one."""
    ensure_memory(db, username, body.schema_id)
    db.flush()
    db.execute(text("""
        INSERT INTO schemadecision
            (username, schema_id, problem, issue, subject, message, operation, outcome, reason, date)
        VALUES (:username, :schema_id, :problem, :issue, :subject, :message, :operation, :outcome, :reason, :date)
        ON CONFLICT (username, schema_id, problem) DO UPDATE SET
            issue = excluded.issue, subject = excluded.subject, message = excluded.message,
            operation = excluded.operation, outcome = excluded.outcome, reason = excluded.reason, date = excluded.date
    """), {**body.model_dump(), "username": username, "date": datetime.now(local_tz)})
    old = decisions_of(db, username, body.schema_id).order_by(SchemaDecision.date.desc()).offset(MAX_DECISIONS).all()
    for item in old:
        db.delete(item)
    db.commit()
    return {"saved": True}


@router.post("/undo/")
def undo(body: UndoRequest, username: active_user, db: db_dependency):
    """Forget a decision, so that the problem can be reported again."""
    removed = decisions_of(db, username, body.schema_id).filter_by(problem=body.problem).delete()
    db.commit()
    return {"removed": bool(removed)}


@router.post("/delete/")
def delete(body: SchemaRequest, username: active_user, db: db_dependency):
    """Forget everything about a schema. Its decisions go with it."""
    removed = db.query(SchemaMemory).filter_by(username=username, schema_id=body.schema_id).delete()
    db.commit()
    return {"removed": bool(removed)}
