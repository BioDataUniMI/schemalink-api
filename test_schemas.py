"""Schemas in the account. Like test_memory, it can use a disposable PostgreSQL database (TEST_DATABASE_URL)."""
import asyncio
from datetime import datetime, timedelta
from unittest.mock import patch

import test_memory
from dependencies import local_tz
from models import Base, Policy, SavedSchema, SchemaMemory, UserSubscribesPolicy
from routers import auth, schemas

GRAPH = {"nodes": [{"id": "n0", "caption": "Città"}], "relationships": []}


class Schemas(test_memory.AccountTest):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        with self.sessions() as db:
            Base.metadata.create_all(db.get_bind(), tables=[
                m.__table__ for m in (Policy, UserSubscribesPolicy, SavedSchema)])
            for name in ("silver", "gold"):
                if db.get(Policy, name) is None:
                    db.add(Policy(name=name, maxAccess=1, threshold=1))
            db.commit()
        self.subscribe("memory_ann", "gold")

    def subscribe(self, username, policy, days=1):
        now = datetime.now(local_tz)
        with self.sessions() as db:
            db.query(UserSubscribesPolicy).filter_by(username=username).delete()
            db.add(UserSubscribesPolicy(username=username, policyName=policy, status="active", numOperations=0,
                                        requestDate=now, startDate=now - timedelta(days=2),
                                        endDate=now + timedelta(days=days)))
            db.commit()

    async def create(self, user="memory_ann", name="City", graph=GRAPH):
        return await self.post("/api/schemas/create/", user, name=name, graph=graph)

    async def call(self, path, user="memory_ann", **body):
        return await self.post(f"/api/schemas/{path}/", user, **body)

    async def test_needs_a_session(self):
        for path in ("list", "load", "create", "save", "delete"):
            for case, status in (({}, 401), ({"token": "forged"}, 401), ({"user": "memory_eve"}, 403)):
                response = await self.post(f"/api/schemas/{path}/", **case, username="memory_ann", id="x", ids=["x"],
                                           name="n", graph={}, revision=1)
                self.assertEqual(response.status_code, status, (path, case))

    async def test_saves_and_reads(self):
        created = (await self.create()).json()
        self.assertEqual(created["revision"], 1)
        changed = {**GRAPH, "description": "d"}
        saved = await self.call("save", id=created["id"], name="Town", graph=changed, revision=1)
        self.assertEqual(saved.json(), {"id": created["id"], "revision": 2})
        self.assertEqual((await self.call("load", id=created["id"])).json(),
                         {"id": created["id"], "name": "Town", "graph": changed, "revision": 2})
        listed = (await self.call("list")).json()
        self.assertEqual([(s["id"], s["name"]) for s in listed["schemas"]], [(created["id"], "Town")])
        self.assertEqual((listed["limit"], listed["allowed"]), (10, True))
        if test_memory.TEST_DATABASE_URL:  # SQLite forgets the time zone
            age = datetime.now(local_tz) - datetime.fromisoformat(listed["schemas"][0]["updated"])
            self.assertLess(abs(age), timedelta(minutes=1))

    async def test_an_old_page_does_not_overwrite(self):
        schema_id = (await self.create()).json()["id"]
        self.assertEqual((await self.call("save", id=schema_id, name="A", graph=GRAPH, revision=1)).status_code, 200)
        self.assertEqual((await self.call("save", id=schema_id, name="B", graph=GRAPH, revision=1)).status_code, 409)
        self.assertEqual((await self.call("load", id=schema_id)).json()["name"], "A")

    async def test_other_users_cannot_reach_it(self):
        self.subscribe("memory_bob", "gold")
        schema_id = (await self.create()).json()["id"]
        self.assertEqual((await self.call("load", "memory_bob", id=schema_id)).status_code, 404)
        self.assertEqual((await self.call("save", "memory_bob", id=schema_id, name="x", graph={}, revision=1)).status_code, 404)
        self.assertEqual((await self.call("delete", "memory_bob", ids=[schema_id])).json(), {"removed": 0})
        self.assertEqual((await self.call("list", "memory_bob")).json()["schemas"], [])
        self.assertEqual((await self.call("load", id=schema_id)).status_code, 200)

    async def test_limits(self):
        with patch.object(schemas, "MAX_SIZE", 50):
            self.assertEqual((await self.create(graph={"a": "è" * 30})).status_code, 413)
        # Together, to check that none passes the limit
        if test_memory.TEST_DATABASE_URL:
            responses = await asyncio.gather(*(self.create(name=str(i)) for i in range(12)))
        else:
            responses = [await self.create(name=str(i)) for i in range(12)]  # one connection for all
        codes = [response.status_code for response in responses]
        self.assertEqual(sorted(codes), [200] * 10 + [409] * 2)
        first = (await self.call("list")).json()["schemas"][0]["id"]
        self.assertEqual((await self.call("save", id=first, name="x", graph=GRAPH, revision=1)).status_code, 200)
        self.assertEqual((await self.call("delete", ids=[first])).json(), {"removed": 1})
        self.assertEqual((await self.create()).status_code, 200)

    async def test_the_plan(self):
        schema_id = (await self.create()).json()["id"]
        for policy, days in (("silver", 1), ("gold", -1)):
            self.subscribe("memory_ann", policy, days)
            self.assertEqual((await self.create()).status_code, 403)
            self.assertEqual((await self.call("save", id=schema_id, name="x", graph={}, revision=1)).status_code, 403)
            listed = (await self.call("list")).json()
            self.assertEqual((len(listed["schemas"]), listed["allowed"], bool(listed["reason"])), (1, False, True))
            self.assertEqual((await self.call("load", id=schema_id)).status_code, 200)
        self.assertEqual((await self.call("delete", ids=[schema_id])).json(), {"removed": 1})

    async def test_deleting_removes_the_memory_too(self):
        first, second = [(await self.create()).json()["id"] for _ in range(2)]
        for schema_id in (first, second):
            await self.post("/api/memory/save/", "memory_ann", schema_id=schema_id, name="n")
        await self.call("delete", ids=[first])
        with self.sessions() as db:
            self.assertEqual([m.schema_id for m in db.query(SchemaMemory)], [second])
        with patch.object(auth, "send_email"):
            self.assertEqual((await self.post("/api/auth/delete-account/", "memory_ann")).status_code, 200)
        with self.sessions() as db:
            self.assertEqual((db.query(SavedSchema).count(), db.query(SchemaMemory).count()), (0, 0))
