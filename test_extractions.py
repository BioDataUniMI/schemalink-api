"""Extraction quota, with a database in memory."""
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

import main
from dependencies import get_db


class Extractions(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.db = MagicMock()
        main.app.dependency_overrides[get_db] = lambda: self.db
        self.addCleanup(main.app.dependency_overrides.clear)
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test")
        self.addAsyncCleanup(self.client.aclose)

    def subscribe(self, policy, used=0):
        row = (datetime.now() - timedelta(days=1), policy) if policy else None
        self.db.execute.return_value.fetchone.return_value = row
        self.db.query.return_value.filter.return_value.count.return_value = used

    async def test_can_extract(self):
        for user, policy, used, count, allowed, remaining in (
            ("", None, 0, 1, False, None), ("schemalink", None, 0, 1, True, None), ("ann", None, 0, 1, False, None),
            ("ann", "Trial", 20, 5, True, 5), ("ann", "Trial", 20, 6, False, None), ("ann", "Trial", 25, 1, False, None),
            ("ann", "platinum", 999, 9, True, None),
        ):
            self.subscribe(policy, used)
            reply = (await self.client.post("/api/canExtract/", json={"username": user, "count": count})).json()
            self.assertEqual((reply["allowed"], reply.get("remaining")), (allowed, remaining), (user, policy, used, count))

    async def test_extraction_needs_quota(self):
        for route in ("/api/extract/", "/api/extract/stream/"):
            for user, policy, used, status in (("", None, 0, 401), ("ann", None, 0, 403), ("ann", "trial", 25, 403)):
                self.subscribe(policy, used)
                response = await self.client.post(route, json={"username": user, "schema": "s", "text": "t"})
                self.assertEqual(response.status_code, status, (route, user, policy))

    async def test_each_call_is_counted(self):
        self.subscribe("trial", 24)
        reply = SimpleNamespace(status_code=200, json=lambda: {"responses": {"A": 1, "B": 1}, "trace": {"B": 1, "C": 1}})
        engine = MagicMock()
        engine.return_value.__aenter__.return_value.post = AsyncMock(return_value=reply)
        with patch.dict("os.environ", SCHEMALINK_ENGINE_URL="http://engine"), \
                patch("routers.extractions.unavailable", AsyncMock(return_value=None)), \
                patch("routers.extractions.httpx.AsyncClient", engine):
            response = await self.client.post("/api/extract/", json={"username": "ann", "schema": "s", "text": "t"})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len({call.args[0].date for call in self.db.add.call_args_list}), 3)
        self.db.commit.assert_called_once()

    async def test_monitor_and_plans_need_a_policy(self):
        for operation, policy, used, allowed in (
            ("MonitorSchema", "silver", 0, False), ("MonitorSchema", "gold", 99, True),
            ("PreparePlan", "silver", 0, False), ("PreparePlan", "gold", 0, True), ("PreparePlan", "gold", 99, False),
            ("PreparePlan", "platinum", 99, True), ("FixInconsistencies", "silver", 0, True),
        ):
            self.db.execute.return_value.fetchone.return_value = (datetime.now(), policy)
            self.db.execute.return_value.scalar.side_effect = [50, used]
            reply = (await self.client.post("/api/canPerformOperation/", json={"username": "ann", "operation": operation})).json()
            self.assertEqual(reply["allowed"], allowed, (operation, policy, used))
