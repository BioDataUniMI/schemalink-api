"""Memory of the schemas and signed session. By default the database is in memory; set TEST_DATABASE_URL to a
disposable PostgreSQL database, with the tables of authentication_database.sql, to use that one."""
import os
from datetime import date, timedelta
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

import httpx
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import main
from dependencies import get_db
from models import Base, SchemaDecision, SchemaMemory, User
from routers import memory
from security import create_access_token, hash_password

TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL")
USERS = {"memory_ann": "active", "memory_bob": "active", "memory_eve": "blocked"}
PROBLEM = "0123456789abcdef"


def new_engine():
    if TEST_DATABASE_URL:
        return create_engine(TEST_DATABASE_URL)
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    event.listen(engine, "connect", lambda connection, _: connection.execute("PRAGMA foreign_keys = ON"))
    Base.metadata.create_all(engine, tables=[model.__table__ for model in (User, SchemaMemory, SchemaDecision)])
    return engine


class AccountTest(IsolatedAsyncioTestCase):
    """Three users, one of them blocked, and requests with their session."""

    async def asyncSetUp(self):
        engine = new_engine()
        self.addCleanup(engine.dispose)
        self.sessions = sessionmaker(bind=engine)
        self.remove_users()
        self.addCleanup(self.remove_users)
        with self.sessions() as db:
            db.add_all(User(username=name, email=f"{name}@example.org", password="x", firstName="A", lastName="B",
                            birthDate=date(2000, 1, 1), status=status) for name, status in USERS.items())
            db.commit()

        def session():
            with self.sessions() as db:
                yield db

        main.app.dependency_overrides[get_db] = session
        self.addCleanup(main.app.dependency_overrides.clear)

    def remove_users(self):
        with self.sessions() as db:
            db.query(User).filter(User.username.in_(USERS)).delete()
            db.commit()

    async def post(self, path, user=None, token=None, **body):
        token = token or (user and create_access_token({"sub": user}))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test",
                                     cookies={"access_token": token} if token else {}) as client:
            return await client.post(path, json=body)


class Memory(AccountTest):
    async def load(self, user, schema_id="s"):
        return (await self.post("/api/memory/load/", user, schema_id=schema_id)).json()

    async def decide(self, user="memory_ann", **changes):
        return await self.post("/api/memory/decide/", user, **{
            "schema_id": "s", "problem": PROBLEM, "issue": "missing_parent", "subject": "Truck",
            "message": "Every Truck is a Vehicle.", "outcome": "ignored", **changes})

    async def test_only_a_valid_session_passes(self):
        expired = create_access_token({"sub": "memory_ann"}, timedelta(minutes=-1))
        for path in ("auth/renew", "memory/load", "memory/save", "memory/decide", "memory/undo", "memory/delete"):
            for case, status in (({}, 401), ({"token": expired}, 401), ({"token": "forged"}, 401),
                                 ({"user": "memory_eve"}, 403), ({"user": "memory_nobody"}, 403)):
                # The name in the body gives no access
                response = await self.post(f"/api/{path}/", **case, username="memory_ann", schema_id="s", problem=PROBLEM,
                                           issue="i", subject="s", message="m", outcome="ignored")
                self.assertEqual(response.status_code, status, (path, case))

    async def test_renewal_gives_a_new_cookie(self):
        response = await self.post("/api/auth/renew/", "memory_ann")
        self.assertEqual(response.json(), {"username": "memory_ann"})
        self.assertIn("HttpOnly", response.headers["set-cookie"])
        renewed = await self.post("/api/memory/load/", token=response.cookies["access_token"], schema_id="s")
        self.assertEqual(renewed.json()["username"], "memory_ann")

    async def test_login_opens_the_memory(self):
        with self.sessions() as db:
            db.get(User, "memory_ann").password = hash_password("secret")
            db.commit()
        login = await self.post("/api/auth/login/", username="memory_ann", password="secret")
        response = await self.post("/api/memory/load/", token=login.cookies["access_token"], schema_id="s")
        self.assertEqual(response.json()["username"], "memory_ann")

    async def test_partial_updates(self):
        self.assertEqual(await self.load("memory_ann"), {
            "username": "memory_ann", "results": None, "decisions": []})
        await self.post("/api/memory/save/", "memory_ann", schema_id="s", results={"verdicts": {PROBLEM: None}})
        await self.post("/api/memory/save/", "memory_ann", schema_id="s", name="Trasporti")
        self.assertEqual((await self.load("memory_ann"))["results"], {"verdicts": {PROBLEM: None}})

    async def test_decisions(self):
        await self.decide()
        await self.decide(outcome="rejected", reason="Not here")
        [decision] = (await self.load("memory_ann"))["decisions"]
        self.assertEqual((decision["outcome"], decision["reason"], decision["subject"]), ("rejected", "Not here", "Truck"))
        undone = await self.post("/api/memory/undo/", "memory_ann", schema_id="s", problem=PROBLEM)
        self.assertEqual(undone.json(), {"removed": True})
        self.assertEqual((await self.load("memory_ann"))["decisions"], [])

    async def test_users_do_not_share_memory(self):
        await self.post("/api/memory/save/", "memory_ann", schema_id="s", results={"of": "Ann"})
        await self.decide()
        self.assertEqual((await self.load("memory_bob"))["decisions"], [])
        await self.post("/api/memory/save/", "memory_bob", schema_id="s", results={"of": "Bob"})
        await self.post("/api/memory/undo/", "memory_bob", schema_id="s", problem=PROBLEM)
        await self.post("/api/memory/delete/", "memory_bob", schema_id="s")
        found = await self.load("memory_ann")
        self.assertEqual((found["results"], len(found["decisions"])), ({"of": "Ann"}, 1))

    async def test_delete_forgets_the_decisions(self):
        await self.decide()
        await self.decide(schema_id="other")
        self.assertEqual((await self.post("/api/memory/delete/", "memory_ann", schema_id="s")).json(), {"removed": True})
        self.assertEqual((await self.load("memory_ann"))["decisions"], [])
        self.assertEqual(len((await self.load("memory_ann", "other"))["decisions"]), 1)

    async def test_limits(self):
        for changes in ({"problem": "Truck"}, {"outcome": "maybe"}, {"message": "x" * 1001}, {"schema_id": ""}):
            self.assertEqual((await self.decide(**changes)).status_code, 422, changes)
        with patch.object(memory, "MAX_RESULTS", 5):
            response = await self.post("/api/memory/save/", "memory_ann", schema_id="s", results={"a": "long"})
            self.assertEqual(response.status_code, 413)
        with patch.object(memory, "MAX_DECISIONS", 2):
            for digit in "123":
                await self.decide(problem=digit * 16)
            kept = [item["problem"][0] for item in (await self.load("memory_ann"))["decisions"]]
            self.assertEqual(kept, ["3", "2"])
        with patch.object(memory, "MAX_SCHEMAS", 1):
            self.assertEqual((await self.decide(schema_id="another")).status_code, 409)
            self.assertEqual((await self.decide()).status_code, 200)
