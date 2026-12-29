"""Figures for the administration dashboard."""
from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from sqlalchemy import text

from dependencies import db_dependency, get_db

router = APIRouter()


# All subscription
@router.post("/api/dashboard-subscriptions/")
async def dashboard_subscriptions(db: db_dependency):
    try:
        result = db.execute (
            text ("""
                SELECT policyName, COUNT(*) as count
                FROM UserSubscribesPolicy
                WHERE status = 'active'
                GROUP BY policyName
            """)
        )

        data = result.fetchall()
        response = {policy: count for policy, count in data}

        return response

    except Exception as e:
        print(f"Error: {e}")
        return JSONResponse(status_code=500, content={"message": "Internal server error"})


# Most active users
@router.get("/api/most-active-users/")
async def most_active_users(db: db_dependency):
    try:
        query = text("""
            SELECT username, COUNT(*) AS operations_count
            FROM UserMadeOperation
            GROUP BY username
            ORDER BY operations_count DESC
            LIMIT 10
        """)

        result = db.execute(query)
        data = result.fetchall()

        response = [{"username": row.username, "operations_count": row.operations_count} for row in data]
        return response

    except Exception as e:
        print(f"Error: {e}")
        return JSONResponse(status_code=500, content={"message": "Internal server error"})


# Operations by policy category
@router.get("/api/operations-by-policy-category")
async def operations_by_policy_category(db=Depends(get_db)):
    try:
        query = text("""
            SELECT
                usp.policyName AS policy,
                c.name AS category,
                COUNT(*) AS count
            FROM UserSubscribesPolicy usp
            JOIN UserMadeOperation umo ON umo.username = usp.username
            JOIN OperationIsCategory oic ON oic.operationName = umo.operationName
            JOIN Category c ON c.name = oic.categoryName
            GROUP BY usp.policyName, c.name
            ORDER BY usp.policyName, c.name
        """)

        result = db.execute(query)
        rows = result.fetchall()

        data = {}
        for row in rows:
            policy = row.policy
            category = row.category
            count = row.count

            if policy not in data:
                data[policy] = {}
            data[policy][category] = count

        return data

    except Exception as e:
        print(f"Error: {e}")
        return JSONResponse(status_code=500, content={"message": "Internal server error"})


# User growth by policy
@router.get("/api/user-growth-by-policy")
async def user_growth_by_policy(db=Depends(get_db)):
    try:
        query = text("""
            SELECT
                DATE_TRUNC('month', startDate) AS month,
                policyName,
                COUNT(DISTINCT username) AS active_users
            FROM UserSubscribesPolicy
            WHERE status = 'active'
            GROUP BY month, policyName
            ORDER BY month, policyName
        """)

        result = db.execute(query)
        rows = result.fetchall()

        data = {}
        for row in rows:
            month_str = row.month.strftime('%Y-%m')
            policy = row.policyname
            active_users = row.active_users

            if month_str not in data:
                data[month_str] = {"month": month_str, "trial": 0, "silver": 0, "gold": 0, "platinum": 0}
            data[month_str][policy] = active_users

        sorted_data = [data[month] for month in sorted(data.keys())]

        return sorted_data

    except Exception as e:
        print(f"Error: {e}")
        return JSONResponse(status_code=500, content={"message": "Internal server error"})


# Average latency by policy
@router.get("/api/average-latency-by-policy")
async def average_latency_by_policy(db=Depends(get_db)):
    try:
        query = text("""
            WITH UserRequests AS (
              SELECT
                umo.username,
                umo.date,
                usp.policyName
              FROM UserMadeOperation umo
              JOIN UserSubscribesPolicy usp ON umo.username = usp.username
                AND umo.date >= usp.startDate
                AND (usp.endDate IS NULL OR umo.date <= usp.endDate)
                AND usp.status = 'active'
            ),
            RankedRequests AS (
              SELECT
                username,
                policyName,
                date,
                LEAD(date) OVER (PARTITION BY username ORDER BY date) AS next_date
              FROM UserRequests
            ),
            Differences AS (
              SELECT
                policyName,
                EXTRACT(EPOCH FROM (next_date - date)) AS latency_seconds
              FROM RankedRequests
              WHERE next_date IS NOT NULL
            )
            SELECT
              policyName,
              AVG(latency_seconds) AS avg_latency_seconds
            FROM Differences
            GROUP BY policyName
            ORDER BY policyName
        """)

        result = db.execute(query)
        rows = result.fetchall()

        data = { "trial": 0, "silver": 0, "gold": 0, "platinum": 0 }
        for row in rows:
            policy = row.policyname
            avg_latency = float(row.avg_latency_seconds)
            data[policy] = avg_latency

        return data

    except Exception as e:
        print(f"Error: {e}")
        return JSONResponse(status_code=500, content={"message": "Internal server error"})
