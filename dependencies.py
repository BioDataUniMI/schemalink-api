"""What the routers share: settings and the database session."""
import os
from typing import Annotated

import pytz
from dotenv import load_dotenv
from fastapi import Depends
from sqlalchemy.orm import Session

from database import SessionLocal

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
