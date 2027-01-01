"""Which models an extraction may use, without external services."""
import json
import os
from unittest import IsolatedAsyncioTestCase
from unittest.mock import MagicMock, patch

import httpx

import main
from dependencies import get_db
from routers import extractions

ENGINE = "http://engine.test/engine/api/v1/extract"


class ExtractionModels(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.available = {model: "" for model in extractions.EXTRACTION_MODELS}
        self.engine_calls = []

        def engine(request):
            self.engine_calls.append(request)
            if request.url.path == "/engine/api/list-models":
                return httpx.Response(200, json={"available_models": self.available})
            return httpx.Response(200, text='data: {"type": "done", "responses": {}, "trace": {}}\n\n')

        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test")
        self.addAsyncCleanup(self.client.aclose)
        real_client = httpx.AsyncClient
        main.app.dependency_overrides[get_db] = lambda: MagicMock()
        self.addCleanup(main.app.dependency_overrides.clear)
        for mocked in (
            patch.dict(os.environ, SCHEMALINK_ENGINE_URL=ENGINE),
            patch.object(extractions.httpx, "AsyncClient",
                         lambda **options: real_client(transport=httpx.MockTransport(engine), **options)),
        ):
            mocked.start()
            self.addCleanup(mocked.stop)

    async def extract(self, **body):
        return await self.client.post(
            "/api/extract/stream/", json={"username": "schemalink", "schema": "id: x", "text": "x", **body}
        )

    async def test_the_chosen_model_reaches_the_engine(self):
        for body, expected in (({}, "qwen3.5:35b"), ({"model": "qwen3.5:9b"}, "qwen3.5:9b")):
            response = await self.extract(**body)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertIn("done", response.text)
            self.assertEqual(self.engine_calls[-1].url.path, "/engine/api/v2/extract")
            self.assertEqual(json.loads(self.engine_calls[-1].content)["model"], expected)

    async def test_other_models_never_reach_the_engine(self):
        for path in ("/api/extract/", "/api/extract/stream/"):
            for model in ("gpt-4o", "gpt-4o-mini", "qwen3.5:122b"):
                response = await self.client.post(
                    path, json={"username": "schemalink", "schema": "x", "text": "x", "model": model}
                )
                self.assertEqual(response.status_code, 400)
        self.assertEqual(self.engine_calls, [])

    async def test_an_engine_without_qwen_does_not_receive_the_text(self):
        self.available = {"gpt-4.1": ""}
        response = await self.extract()
        self.assertEqual(response.status_code, 503)
        self.assertIn("does not support", response.json()["error"])
        self.assertEqual(len(self.engine_calls), 1)
