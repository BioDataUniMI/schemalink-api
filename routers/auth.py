"""Registration, login and account removal."""
import logging
from datetime import date, datetime, timedelta

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel

import models
from dependencies import active_user, admin_email, db_dependency, local_tz
from gmail_service import send_email
from security import (ACCESS_TOKEN_EXPIRE_MINUTES, create_access_token, get_current_user, hash_password,
                      set_session_cookie, verify_password)

router = APIRouter()


class UserBase(BaseModel):
    username: str
    email: str
    password: str
    firstName: str
    lastName: str
    birthDate: date
    status: str


class UserLogin(BaseModel):
    username: str
    password: str


# Register a User
@router.post("/api/auth/register/")
async def register_user(user: UserBase, db: db_dependency):
    existing_user = db.query(models.User).filter(models.User.username == user.username).first()

    if existing_user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="username already exists."
        )

    existing_email = db.query(models.User).filter(models.User.email == user.email).first()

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


    hashed_pw = hash_password(user.password)

    db_user = models.User(
        username=user.username,
        email=user.email,
        password=hashed_pw,
        firstName=user.firstName,
        lastName=user.lastName,
        birthDate=user.birthDate,
        status="pending"
    )
    db.add(db_user)
    db.commit()
    db.refresh(db_user)

    subject = "New user awaiting approval"
    body = (
        f"A new user has just registered on SchemaLink and is awaiting approval:\n\n"
        f"Username: {user.username}\n"
        f"Email: {user.email}"
        f"\n\nSchemaLink Notification System"
    )

    logging.info(f"Sending email to notify admin of new registration: {user.email}")

    send_email(to_email=admin_email, subject=subject, message=body)

    return {
        "username": db_user.username,
        "email": db_user.email,
        "firstName": db_user.firstName,
        "lastName": db_user.lastName,
        "status": db_user.status
    }


# Login a User and return JWT Token
@router.post("/api/auth/login/")
async def login_user(user: UserLogin, db: db_dependency):
    db_user = db.query(models.User).filter(models.User.username == user.username).first()
    if not db_user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="user account not found."
        )
    if not verify_password(user.password, db_user.password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="incorrect password."
        )
    if db_user.status=='pending':
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="user account not yet approved."
        )
    if db_user.status == "blocked":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="user account is blocked."
        )
    if db_user.status == "disabled":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="user account is disabled."
        )
    access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(data={"sub": db_user.username}, expires_delta=access_token_expires)

    response_data = {
        "message": "Login successful",
        "access_token": access_token,
        "user": {
            "username": db_user.username,
            "email": db_user.email,
            "firstName": db_user.firstName,
            "lastName": db_user.lastName,
            "birthDate": db_user.birthDate.isoformat() if db_user.birthDate else None,
            "status": db_user.status
        }
    }

    response = JSONResponse(content=response_data)
    set_session_cookie(response, access_token)

    return response


# Extend the session of a user who is still working
@router.post("/api/auth/renew/")
def renew_session(username: active_user):
    token = create_access_token({"sub": username}, timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES))
    response = JSONResponse(content={"username": username})
    set_session_cookie(response, token)
    return response


# Logout a User
@router.post("/api/auth/logout/")
async def logout_user():
    response = JSONResponse(content={"message": "Logged out"})
    response.delete_cookie("access_token")
    return response


# Delete user account
@router.post("/api/auth/delete-account/")
async def delete_account(db: db_dependency, current_user: str = Depends(get_current_user)):
    db_user = db.query(models.User).filter(models.User.username == current_user).first()

    db_user.status = "disabled"
    db.commit()
    db.refresh(db_user)

    subscriptions = db.query(models.UserSubscribesPolicy).filter(
        models.UserSubscribesPolicy.username == db_user.username,
        models.UserSubscribesPolicy.status.in_(["active", "pending"])
    ).all()

    for sub in subscriptions:
        if sub.status == "active":
            sub.status = "expired"
            sub.endDate = datetime.now(local_tz)
        elif sub.status == "pending":
            sub.status = "expired"

    # The account stays, disabled, so its schemas and their memory must be deleted here
    db.query(models.SavedSchema).filter(models.SavedSchema.username == db_user.username).delete()
    db.query(models.SchemaMemory).filter(models.SchemaMemory.username == db_user.username).delete()

    db.commit()

    admin_subject = f"Account deletion notice: {db_user.username}"
    admin_body = (
        f"The following user has deleted his account from SchemaLink:\n\n"
        f"Username: {db_user.username}\n"
        f"Email: {db_user.email}\n\n"
        f"SchemaLink Notification System"
    )
    send_email(to_email=admin_email, subject=admin_subject, message=admin_body)

    return JSONResponse(content={"message": "Account successfully deleted."})
