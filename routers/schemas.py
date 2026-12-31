"""Schemas that the users keep in their account instead of the browser.

The user always comes from the signed cookie, never from the body of the request."""
import json
import uuid
from datetime import datetime
from typing import Annotated, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from dependencies import active_user, db_dependency, local_tz
from models import SavedSchema, SchemaMemory, User

from .subscriptions import SAVE_OPERATION, operation_permission

router = APIRouter(prefix="/api/schemas")

MAX_SAVED = 10  # for each user
MAX_SIZE = 900_000  # bytes: the web server refuses requests over 1 MB

SchemaId = Annotated[str, Field(min_length=1, max_length=36)]


class SchemaRequest(BaseModel):
    id: SchemaId


class DeleteRequest(BaseModel):
    ids: List[SchemaId] = Field(min_length=1, max_length=MAX_SAVED)


class NewSchema(BaseModel):
    name: str = Field(max_length=300)
    graph: dict


class SchemaUpdate(NewSchema):
    id: SchemaId
    revision: int  # the one that the page last read or wrote


def graph_text(graph):
    text = json.dumps(graph, ensure_ascii=False, separators=(",", ":"))
    if len(text.encode()) > MAX_SIZE:
        raise HTTPException(413, "The schema is too large to be saved in your account.")
    return text


def require_plan(db, username):
    permission = operation_permission(db, username, SAVE_OPERATION)
    if not permission["allowed"]:
        raise HTTPException(403, permission["reason"])


def saved(db, username, schema_id):
    schema = db.query(SavedSchema).filter_by(username=username, id=schema_id).first()
    if schema is None:
        raise HTTPException(404, "This schema is no longer in your account.")
    return schema


@router.post("/list/")
def list_schemas(username: active_user, db: db_dependency):
    """The schemas of the user, latest first. They stay readable when the plan ends."""
    permission = operation_permission(db, username, SAVE_OPERATION)
    rows = db.query(SavedSchema.id, SavedSchema.name, SavedSchema.updated).filter_by(username=username).order_by(
        SavedSchema.updated.desc()).all()
    return {
        "schemas": [{"id": row.id, "name": row.name, "updated": row.updated.isoformat()} for row in rows],
        "limit": MAX_SAVED,
        "allowed": permission["allowed"],
        "reason": permission.get("reason"),
    }


@router.post("/load/")
def load(body: SchemaRequest, username: active_user, db: db_dependency):
    schema = saved(db, username, body.id)
    return {"id": schema.id, "name": schema.name, "graph": json.loads(schema.graph), "revision": schema.revision}


@router.post("/create/")
def create(body: NewSchema, username: active_user, db: db_dependency):
    require_plan(db, username)
    graph = graph_text(body.graph)
    # Two requests at the same time must not pass the limit: the second waits here
    db.query(User.username).filter_by(username=username).with_for_update().one()
    if db.query(SavedSchema).filter_by(username=username).count() >= MAX_SAVED:
        raise HTTPException(409, f"Your account already has {MAX_SAVED} schemas. Delete one to save another.")
    now = datetime.now(local_tz)
    schema = SavedSchema(username=username, id=str(uuid.uuid4()), name=body.name, graph=graph, revision=1,
                         created=now, updated=now)
    db.add(schema)
    db.commit()
    return {"id": schema.id, "revision": schema.revision}


@router.post("/save/")
def save(body: SchemaUpdate, username: active_user, db: db_dependency):
    """Replace a schema, unless another page has changed it since it was read."""
    require_plan(db, username)
    changed = db.query(SavedSchema).filter_by(username=username, id=body.id, revision=body.revision).update({
        "name": body.name, "graph": graph_text(body.graph), "revision": body.revision + 1,
        "updated": datetime.now(local_tz)})
    db.commit()
    if not changed:
        saved(db, username, body.id)
        raise HTTPException(409, "This schema was changed in another window or device.")
    return {"id": body.id, "revision": body.revision + 1}


@router.post("/delete/")
def delete(body: DeleteRequest, username: active_user, db: db_dependency):
    """Delete some schemas, and what the monitor remembers of them."""
    removed = db.query(SavedSchema).filter(SavedSchema.username == username, SavedSchema.id.in_(body.ids)).delete()
    db.query(SchemaMemory).filter(SchemaMemory.username == username, SchemaMemory.schema_id.in_(body.ids)).delete()
    db.commit()
    return {"removed": removed}
