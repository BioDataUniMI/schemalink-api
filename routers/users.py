"""User administration and profile."""
from datetime import date, datetime
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

import models
from dependencies import db_dependency, get_db
from security import hash_password

router = APIRouter()


class UserResponse(BaseModel):
    username: str
    email: str
    firstName: str
    lastName: str
    birthDate: date
    status: str

    class Config:
        orm_mode = True


class UpdateUserStatusRequest(BaseModel):
    username: str
    newStatus: str


class UserUpdateRequest(BaseModel):
    username: str
    email: Optional[str] = Field(default=None)
    firstName: Optional[str] = Field(default=None)
    lastName: Optional[str] = Field(default=None)
    birthDate: Optional[str] = Field(default=None)
    password: Optional[str] = Field(default=None)


# Get all users
@router.post("/api/get-users/", response_model=List[UserResponse])
async def get_users(db: db_dependency):
    db_users = db.query(models.User).all()

    return db_users


# Update user status
@router.post("/api/update-status/")
async def update_user_status( status_update: UpdateUserStatusRequest, db: db_dependency):
    user = db.query(models.User).filter(models.User.username == status_update.username).first()

    if not user:
        raise HTTPException(
            status_code=404,
            detail="User not found"
        )

    # Business rule validation on the backend side
    valid_transitions = {
        "pending": ["active", "disabled"],
        "active": ["disabled", "blocked"],
        "blocked": ["active"]
    }

    current_status = user.status
    new_status = status_update.newStatus

    if current_status not in valid_transitions or new_status not in valid_transitions[current_status]:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid status change from {current_status} to {new_status}"
        )

    user.status = new_status
    db.commit()
    db.refresh(user)

    return {
        "message": f"Status of {user.username} updated from {current_status} to {new_status}",
        "user": {
            "username": user.username,
            "status": user.status
        }
    }


# Update a user
@router.patch("/api/update-user/")
async def update_user(user_update: UserUpdateRequest, db: Session = Depends(get_db)):
    user = db.query(models.User).filter(models.User.username == user_update.username).first()

    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found"
        )

    if user_update.firstName:
        user.firstName = user_update.firstName
    if user_update.lastName:
        user.lastName = user_update.lastName
    if user_update.email:
        existing_email = db.query(models.User).filter(models.User.email == user_update.email).first()
        if existing_email:
            if existing_email.status == "pending":
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="email already exists and is pending approval."
                )
            elif existing_email.status == "active":
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="email already exists."
                )
            elif existing_email.status == "blocked":
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="email already exists and is blocked."
                )
        user.email = user_update.email
    if user_update.birthDate:
        try:
            user.birthDate = datetime.strptime(user_update.birthDate, "%Y-%m-%d").date()
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail="Invalid birthDate format. Use YYYY-MM-DD."
            )
    if user_update.password:
        user.password = hash_password(user_update.password)
    db.commit()
    db.refresh(user)
    return {
        "username": user.username,
        "email": user.email,
        "firstName": user.firstName,
        "lastName": user.lastName,
        "birthDate": user.birthDate.isoformat() if user.birthDate else None,
        "status": user.status
    }
