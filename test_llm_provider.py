import unittest
from unittest.mock import AsyncMock, patch

import httpx

from llm_provider import OpenModelError, complete, embed

SCHEMA = {"type": "object", "required": ["pairs"], "properties": {"pairs": {"type": "array"}}}
PARAMS = {
    "model": "gpt-4o-mini",
    "messages": [{"role": "user", "content": "test"}],
    "response_format": {"type": "json_schema", "json_schema": {"name": "pairs", "schema": SCHEMA}},
}


class ProviderTests(unittest.IsolatedAsyncioTestCase):
    async def test_open_model_schema(self):
        with patch("httpx.AsyncClient.post") as post:
            post.return_value = httpx.Response(200, request=httpx.Request("POST", "http://localhost"),
                                               json={"message": {"content": '{"pairs":[]}'}})
            self.assertEqual(await complete(PARAMS, provider="open"), '{"pairs":[]}')
            data = post.call_args.kwargs["json"]
            self.assertEqual(data["format"], SCHEMA)
            self.assertEqual(data["model"], "qwen3.5:35b")
            self.assertFalse(data["think"])
            post.return_value = httpx.Response(200, request=httpx.Request("POST", "http://localhost"),
                                               json={"message": {"content": '{"pairs":0}'}})
            with self.assertRaises(OpenModelError):
                await complete(PARAMS, provider="open")

    async def test_no_fallback(self):
        with patch("llm_provider.AsyncOpenAI") as cloud, patch("httpx.AsyncClient.post") as post:
            post.side_effect = httpx.ConnectError("unavailable")
            with self.assertRaises(OpenModelError):
                await complete(PARAMS, provider="open")
            cloud.assert_not_called()

    async def test_openai(self):
        with patch("llm_provider.AsyncOpenAI") as cloud:
            client = cloud.return_value.__aenter__.return_value
            create = client.chat.completions.create = AsyncMock()
            create.return_value.choices = [unittest.mock.Mock()]
            create.return_value.choices[0].message.content = "ok"
            self.assertEqual(await complete(PARAMS, provider="openai"), "ok")
            create.assert_awaited_once_with(**PARAMS)

    async def test_embeddings_stay_with_the_provider(self):
        with patch("llm_provider.AsyncOpenAI") as cloud, patch("httpx.AsyncClient.post") as post:
            post.return_value = httpx.Response(200, request=httpx.Request("POST", "http://localhost"),
                                               json={"embeddings": [[1.0]]})
            self.assertEqual(await embed(["text"], provider="open"), [[1.0]])
            self.assertEqual(post.call_args.kwargs["json"]["input"], ["text"])
            await embed(["text"], provider="open", query=True)
            self.assertTrue(post.call_args.kwargs["json"]["input"][0].startswith("Instruct: "))
            for failure in ({"side_effect": httpx.ConnectError("unavailable")},
                            {"return_value": httpx.Response(200, request=httpx.Request("POST", "http://localhost"), json={})}):
                post.configure_mock(**{"side_effect": None, **failure})
                with self.assertRaises(OpenModelError):
                    await embed(["text"], provider="open")
            cloud.assert_not_called()

            post.reset_mock()
            create = cloud.return_value.__aenter__.return_value.embeddings.create = AsyncMock()
            create.return_value.data = [unittest.mock.Mock(embedding=[2.0])]
            self.assertEqual(await embed(["text"], provider="openai", query=True), [[2.0]])
            create.assert_awaited_once_with(model="text-embedding-3-small", input=["text"])
            post.assert_not_called()
