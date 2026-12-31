"""Subscriptions to a policy, and the operations that each policy allows."""
import logging
from datetime import datetime, timedelta
from typing import List, Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sqlalchemy import text

import models
from dependencies import admin_email, db_dependency, local_tz
from gmail_service import send_email

from .extractions import EXTRACTION_LIMITS
from .users import UpdateUserStatusRequest

router = APIRouter()


class UsernameRequest(BaseModel):
    username: str


class OperationRequest(BaseModel):
    username: str
    operation: str


class UserSubscribesPolicyBase(BaseModel):
    username: str
    startDate: Optional[datetime] = None
    endDate: Optional[datetime] = None
    requestDate: datetime
    status: str
    policyName: str

    class Config:
        orm_mode = True


class UserSubscribesPolicyRequest(BaseModel):
    username: str
    policyName: str


class UserMadeOperationInput(BaseModel):
    username: str
    operationName: str


# Get all user subscriptions to policies
@router.post("/api/get-user-subscriptions/", response_model=List[UserSubscribesPolicyBase])
async def get_user_subscriptions(db: db_dependency):
    db_subscriptions = db.query(models.UserSubscribesPolicy).all()

    return db_subscriptions


# Update user policy status
@router.post("/api/update-subscription-status/")
async def update_subscription_status( status_subscription_update: UpdateUserStatusRequest, db: db_dependency):
    policySubscription = db.query(models.UserSubscribesPolicy).filter(
        models.UserSubscribesPolicy.username == status_subscription_update.username,
        models.UserSubscribesPolicy.status == "pending"
    ).first()

    if not policySubscription:
        raise HTTPException(
            status_code=404,
            detail="Policy subscription not found"
        )

    # Business rule validation on the backend side
    valid_transitions = {
        "pending": ["active", "rejected"],
    }

    current_status = policySubscription.status
    new_status = status_subscription_update.newStatus

    if current_status not in valid_transitions or new_status not in valid_transitions[current_status]:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid status change from {current_status} to {new_status}"
        )

    policySubscription.status = new_status

    if new_status == "active":
        now = datetime.now(local_tz)

        existing_active = db.query(models.UserSubscribesPolicy).filter(
            models.UserSubscribesPolicy.username == policySubscription.username,
            models.UserSubscribesPolicy.status == "active",
            models.UserSubscribesPolicy.startDate <= now,
            models.UserSubscribesPolicy.endDate >= now
        ).first()

        residual_operations = 0

        if existing_active and policySubscription.policyName != "platinum":
            used_operations = db.query(models.UserMadeOperation).filter(
                models.UserMadeOperation.username == existing_active.username,
                models.UserMadeOperation.date >= existing_active.startDate,
                models.UserMadeOperation.date <= existing_active.endDate
            ).count()

            total_allowed = existing_active.numOperations or 0
            residual_operations = max(total_allowed - used_operations, 0)

        if existing_active:
            existing_active.status = "expired"
            existing_active.endDate = now

        policySubscription.startDate = now

        if policySubscription.policyName == "silver":
            duration_days = 3
            maxAccess = 50
        elif policySubscription.policyName == "gold":
            duration_days = 7
            maxAccess = 100
        elif policySubscription.policyName == "platinum":
            duration_days = 7
            maxAccess = None
        else:
            raise HTTPException(status_code=400, detail="Invalid policy name")

        if policySubscription.policyName != "platinum":
            policySubscription.numOperations = maxAccess + residual_operations
        else:
            policySubscription.numOperations = None

        policySubscription.endDate = now + timedelta(days=duration_days)

    db.commit()
    db.refresh(policySubscription)

    return {
        "message": f"Status of policy of {policySubscription.username} to {policySubscription.policyName} updated from {current_status} to {new_status}",
        "subscription": {
            "username": policySubscription.username,
            "policyName": policySubscription.policyName,
            "status": policySubscription.status,
            "startDate": policySubscription.startDate,
            "endDate": policySubscription.endDate
        }
    }


# User is authorized to perform operation
# These need one of the policies below. The monitor runs by itself and saving asks no model: they are not requests.
MONITOR_OPERATION = "MonitorSchema"
PLAN_OPERATION = "PreparePlan"
SAVE_OPERATION = "SaveSchema"
GOLD_POLICIES = ("gold", "platinum", "admin")
GOLD_OPERATIONS = {
    MONITOR_OPERATION: "The schema monitor is",
    PLAN_OPERATION: "Plans of corrections are",
    SAVE_OPERATION: "Saving schemas in your account is",
}


@router.post("/api/canPerformOperation/")
async def check_user_operation(request_data: OperationRequest, db: db_dependency):
    return JSONResponse(content=operation_permission(db, request_data.username, request_data.operation))


def operation_permission(db, username, operation):
    """{allowed, reason, policy} for an operation of this user."""

    #print("Username received:", username)
    #print("Operation received:", operation)

    # Username null
    if not username:
        return {"allowed": False, "reason": "You must register to request intelligent operations."}

    # Admin user
    if username == "schemalink":
        return {"allowed": True}

    now = datetime.now(local_tz)

    # Active policy
    policy_subscription = db.execute(
        text ("""
        SELECT startDate, policyName
        FROM UserSubscribesPolicy
        WHERE username = :username
        AND startDate <= :now
        AND endDate >= :now
        AND status = 'active'
        ORDER BY startDate DESC
        LIMIT 1
        """),
        {"username": username, "now": now}
    ).fetchone()

    if not policy_subscription:
        return {"allowed": False, "reason": "No active subscription policy."}

    start_date = policy_subscription[0]
    policy_name = policy_subscription[1]

    if operation in GOLD_OPERATIONS and policy_name not in GOLD_POLICIES:
        return {"allowed": False, "reason": f"{GOLD_OPERATIONS[operation]} available from the Gold plan."}
    if operation in (MONITOR_OPERATION, SAVE_OPERATION):
        return {"allowed": True, "policy": policy_name}

    if policy_name == "platinum":
        return {"allowed": True, "policy": policy_name}

    max_access = db.execute(
        text("""
            SELECT numOperations
            FROM UserSubscribesPolicy
            WHERE username = :username
            AND startDate <= :now
            AND endDate >= :now
            AND status = 'active'
        """),
        {"username": username, "now": now}
    ).scalar()

    # Operations performed by the user
    user_ops_count = db.execute(
        text("""SELECT COUNT(*)
        FROM UserMadeOperation
        WHERE username = :username
        AND date >= :start_date
        """),
        {"username": username, "start_date": start_date}
    ).scalar()

    if user_ops_count >= max_access:
        return {"allowed": False, "reason": "You reached the maximum number of intelligent requests for your policy."}

    return {"allowed": True, "policy": policy_name}


# User made operation
@router.post("/api/user-operation/")
async def log_user_operation(operation: UserMadeOperationInput, db: db_dependency):
    try:
        now = datetime.now(local_tz)

        db_operation = models.UserMadeOperation(
            username=operation.username,
            operationName=operation.operationName,
            date=now
        )

        db.add(db_operation)
        db.commit()
        db.refresh(db_operation)

        threshold_reached = False
        policy = None
        subscription = None

        if (operation.username != "schemalink"):

            subscription = db.query(models.UserSubscribesPolicy).filter(
                models.UserSubscribesPolicy.username == operation.username,
                models.UserSubscribesPolicy.status == 'active'
            ).order_by(models.UserSubscribesPolicy.startDate.desc()).first()

            if subscription:
                policy = db.query(models.Policy).filter_by(name=subscription.policyName).first()

                if policy:
                    op_count = db.query(models.UserMadeOperation).filter(
                        models.UserMadeOperation.username == operation.username,
                        models.UserMadeOperation.date >= subscription.startDate,
                        models.UserMadeOperation.date <= now
                    ).count()

                    threshold_reached = False

                    if (policy.name != "platinum"):
                        threshold = policy.threshold if policy.threshold is not None else 0
                        if op_count == (subscription.numOperations - threshold):
                            threshold_reached = True
                            user = db.query(models.User).filter_by(username=operation.username).first()
                            if user:
                                subject = f"You have {policy.threshold} operations remaining on your '{policy.name}' plan"
                                body = (
                                    f"Hi {user.username},\n\n"
                                    f"You have {policy.threshold} intelligent requests remaining"
                                    f"under your current '{policy.name}' subscription plan.\n\n"
                                    f"Once you reach the limit of {subscription.numOperations} intelligent requests, your subscription will expire "
                                    f"and you will no longer be able to use intelligent requests.\n\n"
                                    f"To continue uninterrupted, consider upgrading or renewing your plan.\n\n"
                                    f"Thank you for using SchemaLink!\n"
                                    f"\nBest regards,\n"
                                    f"The SchemaLink Team"
                                )
                                send_email(to_email=user.email, subject=subject, message=body)

                        if op_count >= subscription.numOperations:
                            subscription.status = 'expired'
                            subscription.endDate = now
                            db.commit()

        return {
            "message": "Operation logged successfully.",
            "thresholdReached": threshold_reached,
            "data": {
                "username": db_operation.username,
                "operationName": db_operation.operationName,
                "date": db_operation.date,
                "policyName": policy.name if policy else None,
                "policyThreshold": policy.threshold if policy else None,
                "policyMaxAccess": subscription.numOperations if subscription else None
            }
        }
    except Exception as e:
        print(f"Error: {e}")
        return JSONResponse(status_code=500, content={"message": "Internal server error"})


# User subscribes to a policy
@router.post("/api/subscribe-policy/")
async def subscribe_policy( data: UserSubscribesPolicyRequest, db: db_dependency):
    user = db.query(models.User).filter(models.User.username == data.username).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    now = datetime.now(local_tz)

    pending_policy = db.execute(
        text("""
        SELECT policyName FROM UserSubscribesPolicy
        WHERE username = :username
        AND status = 'pending'
        """),
        {"username": data.username}
    ).fetchone()

    if pending_policy:
        raise HTTPException(
            status_code=400,
            detail="User already has a pending policy request."
        )

    active_policy = db.execute(
        text ("""
        SELECT policyName AS "policyName", requestDate AS "requestDate"
        FROM UserSubscribesPolicy
        WHERE username = :username
        AND startDate <= :now
        AND endDate >= :now
        AND status = 'active'
        """),
        {"username": data.username, "now": now}
    ).mappings().fetchone()

    current_policy = active_policy["policyName"].lower() if active_policy else None
    request_date = active_policy["requestDate"] if active_policy else None

    requested = data.policyName.lower()
    allowed_transitions = {
        None: ["trial", "silver", "gold", "platinum"],     # No policy
        "trial": ["silver", "gold", "platinum"],
        "silver": ["gold", "platinum"],
        "gold": ["platinum"],
        "platinum": []
    }

    if requested not in allowed_transitions[current_policy]:
        raise HTTPException(
            status_code=400,
            detail=f"Cannot subscribe to '{requested}' while having '{current_policy or 'no'}' policy active."
        )

    new_subscription = models.UserSubscribesPolicy(
        username=data.username,
        policyName=data.policyName,
        requestDate = now,
        startDate=None,
        endDate=None,
        status='pending'
    )

    db.add(new_subscription)
    db.commit()
    db.refresh(new_subscription)

    subject = " Policy Subscription Request Pending Approva"
    body = (
        f"The user **{data.username}** has requested to subscribe to the **{data.policyName}** policy."
        f"\n\nSchemaLink Notification System"
    )

    logging.info(f"Sending email to notify policy request")

    send_email(to_email=admin_email, subject=subject, message=body)

    return {
        "message": "Policy subscription request created successfully.",
        "data": {
            "username": new_subscription.username,
            "policyName": new_subscription.policyName,
            "requestDate": new_subscription.requestDate
        }
    }


# Get user subscription details
@router.post("/api/get-user-subscription-details/")
async def get_user_subscription_details(request: UsernameRequest, db: db_dependency):
    username = request.username

    user = db.query(models.User).filter(models.User.username == username).first()

    if not user:
        raise HTTPException(
            status_code=404,
            detail="User not found"
        )

    subscription = db.query(models.UserSubscribesPolicy).filter(
        models.UserSubscribesPolicy.username == username,
        models.UserSubscribesPolicy.status == 'active'
    ).order_by(models.UserSubscribesPolicy.requestDate.desc()).first()

    if not subscription:
        return {
            "hasSubscription": False
        }

    policy = db.query(models.Policy).filter(models.Policy.name == subscription.policyName).first()

    operations_done = db.query(models.UserMadeOperation).filter(
        models.UserMadeOperation.username == username,
        models.UserMadeOperation.date >= subscription.startDate,
        models.UserMadeOperation.date <= subscription.endDate
    ).count()

    extractions_done = db.query(models.UserMadeExtraction).filter(
        models.UserMadeExtraction.username == username,
        models.UserMadeExtraction.date >= subscription.startDate,
        models.UserMadeExtraction.date <= subscription.endDate
    ).count()

    max_extractions = EXTRACTION_LIMITS.get(policy.name.lower())

    now = datetime.now(local_tz)
    subscription_end = subscription.endDate.astimezone(local_tz)
    delta = subscription_end - now
    hours_remaining = delta.seconds // 3600 + delta.days * 24
    minutes_remaining = (delta.seconds % 3600) // 60

    remaining_time_str = f"{int(hours_remaining)}:{int(minutes_remaining):02d}"

    return {
        "hasSubscription": True,
        "policyName": policy.name,
        "operationsDone": operations_done,
        "maxAccess": subscription.numOperations,
        "extractionsDone": extractions_done,
        "maxExtractions": max_extractions,
        "hoursRemaining": remaining_time_str,
    }


# Get user subscription active or pending
@router.post("/api/get-user-subscription/")
async def get_user_subscription(request: UsernameRequest, db: db_dependency):
    username = request.username

    user = db.query(models.User).filter(models.User.username == username).first()

    if not user:
        raise HTTPException(
            status_code=404,
            detail="User not found"
        )

    active_sub = db.query(models.UserSubscribesPolicy).filter(
        models.UserSubscribesPolicy.username == username,
        models.UserSubscribesPolicy.status == "active"
    ).order_by(models.UserSubscribesPolicy.requestDate.desc()).first()

    pending_sub = db.query(models.UserSubscribesPolicy).filter(
        models.UserSubscribesPolicy.username == username,
        models.UserSubscribesPolicy.status == "pending"
    ).order_by(models.UserSubscribesPolicy.requestDate.desc()).first()

    return {
        "activePolicyName": active_sub.policyName if active_sub else None,
        "pendingPolicyName": pending_sub.policyName if pending_sub else None
    }
