"""Diagrams that users send to the administrator."""
import os
import tempfile

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel

import models
from dependencies import admin_email, db_dependency
from gmail_service import send_email

router = APIRouter()


class ContributeRequest(BaseModel):
    username: str
    diagramName: str
    graphJson: str


# Contribute on AI store
@router.post("/api/contribute/")
async def contribute_on_ai_store(request: ContributeRequest, db: db_dependency):
    username = request.username
    user = db.query(models.User).filter(models.User.username == username).first()

    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found"
        )

    with tempfile.NamedTemporaryFile(delete=False, suffix=".json", mode='w', encoding='utf-8') as temp_file:
        temp_file.write(request.graphJson)
        temp_file_path = temp_file.name

    subject = "New contribution received"
    body =  (
        f"The gold/platinum user {user.username} ({user.email}) "
        f"proposes the schema '{request.diagramName}' to be included into the AI store. "
        f"See attached file for the SchemaLink JSON internal representation."
        f"\n\nSchemaLink Notification System"
    )

    send_email(to_email=admin_email, subject=subject, message=body, attachment=temp_file_path)

    subject = "Thanks for contributing to the AI store"
    body = (
        f"Hi {user.username},\n\n"
        f"Thank you for contributing to the AI store! "
        f"Your schema '{request.diagramName}' has been received and is under review.\n"
        f"\nBest regards,\n"
        f"The SchemaLink Team"
    )
    to_email = user.email

    send_email(to_email=to_email, subject=subject, message=body)

    os.remove(temp_file_path)

    return JSONResponse(content={"message": "Contribution received successfully"}, status_code=200)
