"""Tests of the article search. No request reaches arXiv."""
import unittest
from unittest.mock import patch

import httpx
from fastapi import FastAPI

from routers import articles

ENTRY = """<entry><id>http://arxiv.org/abs/2105.05621v1</id><title>Climate
  graphs</title><summary> First line
  second &amp; last. </summary><published>2021-05-12T12:30:02Z</published>
  <author><name>A One</name></author><author><name>B Two</name></author>
  <author><name>C Three</name></author><author><name>D Four</name></author></entry>"""
ERROR = "<entry><id>http://arxiv.org/api/errors#x</id><title>Error</title><summary>bad query</summary></entry>"


def feed(*entries):
    return f'<feed xmlns="http://www.w3.org/2005/Atom">{"".join(entries)}</feed>'


class ArxivTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.queries, self.answers = [], []
        articles._cache.clear()
        articles._state.update(last=0.0, waiting=0)
        app = FastAPI()
        app.include_router(articles.router)
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
        real = httpx.AsyncClient

        def answer(request):
            self.queries.append(request.url.params["search_query"])
            status, text = self.answers.pop(0)
            return httpx.Response(status, text=text)

        for patcher in (
            patch.object(articles, "ARXIV_PAUSE", 0),
            patch.object(articles.httpx, "AsyncClient",
                         lambda **options: real(transport=httpx.MockTransport(answer), **options)),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    async def asyncTearDown(self):
        await self.client.aclose()

    async def search(self, *keywords):
        return await self.client.post("/api/articles/arxiv/", json={"keywords": keywords})

    async def test_reads_articles_and_remembers_them(self):
        self.answers = [(200, feed(ENTRY, ERROR))]
        for _ in range(2):
            response = await self.search("climate", 'say "graph"')
            self.assertEqual(response.json(), {"partial": False, "articles": [{
                "id": "2105.05621v1", "title": "Climate graphs", "abstract": "First line second & last.",
                "authors": "A One, B Two, C Three et al.", "year": "2021", "journal": "arXiv"}]})
        self.assertEqual(self.queries, ['all:"climate" AND all:"say graph"'])

    async def test_falls_back_to_any_keyword(self):
        self.answers = [(200, feed()), (200, feed(ENTRY))]
        response = (await self.search("a", "b")).json()
        self.assertTrue(response["partial"])
        self.assertEqual(self.queries, ['all:"a" AND all:"b"', 'all:"a" OR all:"b"'])

    async def test_failures(self):
        for answer in ((503, ""), (200, "not xml")):
            self.answers = [answer]
            self.assertEqual((await self.search("a")).status_code, 502)
        articles._state["waiting"] = articles.MAX_WAITING
        self.assertEqual((await self.search("a")).status_code, 503)
        for keywords in ([], [" "], ["a"] * 4, ["a" * 201]):
            self.assertEqual((await self.search(*keywords)).status_code, 422)
        self.assertEqual((await self.search('"')).json(), {"articles": [], "partial": False})


if __name__ == "__main__":
    unittest.main()
