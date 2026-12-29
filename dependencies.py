"""What the routers share: settings and the database session."""
import os
from typing import Annotated

import pytz
from dotenv import load_dotenv
from fastapi import Depends, HTTPException, status
from sqlalchemy.orm import Session

import models
from database import SessionLocal
from security import get_current_user

load_dotenv(override=True)

local_tz = pytz.timezone("Europe/Rome")
admin_email = os.getenv("ADMIN_EMAIL")


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


db_dependency = Annotated[Session, Depends(get_db)]


def get_active_user(db: db_dependency, username: str = Depends(get_current_user)) -> str:
    """Who is signed in, according to the signed cookie. An account blocked after the login does not pass."""
    user = db.query(models.User).filter(models.User.username == username).first()
    if user is None or user.status != "active":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="user account is not active.")
    return username


active_user = Annotated[str, Depends(get_active_user)]
