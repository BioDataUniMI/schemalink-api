"""Search for articles whose abstracts can be used as extraction text.

PubMed and Crossref are called by the page. arXiv does not allow that, so its search goes through here.
"""
import asyncio
import logging
import time
import xml.etree.ElementTree as ElementTree
from typing import Annotated, List

import httpx
from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StringConstraints

router = APIRouter()

ARXIV_URL = "https://export.arxiv.org/api/query"
ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV_PAUSE = 3  # seconds between two requests, from the terms of use of the arXiv API
MAX_RESULTS = 5
MAX_WAITING = 5
MAX_CACHED = 200

_lock = asyncio.Lock()
_state = {"last": 0.0, "waiting": 0}
_cache = {}


class ArticleSearch(BaseModel):
    keywords: List[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]] = Field(
        min_length=1, max_length=3)


def _text(entry, tag):
    return " ".join((entry.findtext(ATOM + tag) or "").split())


def parse_arxiv(xml):
    """The articles of an Atom answer. arXiv reports its errors as an entry without an article address."""
    articles = []
    for entry in ElementTree.fromstring(xml).iter(ATOM + "entry"):
        address, abstract = _text(entry, "id"), _text(entry, "summary")
        if "/abs/" not in address or not abstract:
            continue
        authors = [_text(author, "name") for author in entry.iter(ATOM + "author")]
        articles.append({
            "id": address.split("/abs/", 1)[1],
            "title": _text(entry, "title"),
            "abstract": abstract,
            "authors": ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else ""),
            "year": _text(entry, "published")[:4],
            "journal": "arXiv",
        })
    return articles


async def _ask_arxiv(terms, operator):
    """One search, at least ARXIV_PAUSE seconds after the previous one."""
    query = f" {operator} ".join(f'all:"{term}"' for term in terms)
    if query in _cache:
        return _cache[query]
    async with _lock:
        if query in _cache:
            return _cache[query]
        await asyncio.sleep(max(0, _state["last"] + ARXIV_PAUSE - time.monotonic()))
        try:
            async with httpx.AsyncClient(timeout=20, headers={"User-Agent": "article-search/1.0"}) as client:
                response = await client.get(ARXIV_URL, params={
                    "search_query": query, "max_results": MAX_RESULTS, "sortBy": "relevance"})
        finally:
            _state["last"] = time.monotonic()
        response.raise_for_status()
        articles = parse_arxiv(response.content)
        if len(_cache) >= MAX_CACHED:
            _cache.pop(next(iter(_cache)))
        _cache[query] = articles
        return articles


@router.post("/api/articles/arxiv/")
async def search_arxiv(body: ArticleSearch):
    """Articles with all the keywords or, if there are none, with at least one (`partial`)."""
    terms = [" ".join(k.replace('"', " ").replace("\\", " ").split()) for k in body.keywords]
    terms = [term for term in terms if term]
    if not terms:
        return {"articles": [], "partial": False}
    if _state["waiting"] >= MAX_WAITING:
        return JSONResponse(status_code=503, content={"error": "Too many arXiv searches, try again in a few seconds."})
    _state["waiting"] += 1
    try:
        articles, partial = await _ask_arxiv(terms, "AND"), False
        if not articles and len(terms) > 1:
            articles = await _ask_arxiv(terms, "OR")
            partial = bool(articles)
        return {"articles": articles, "partial": partial}
    except (httpx.HTTPError, ElementTree.ParseError) as error:
        logging.warning("arXiv search failed: %r", error)
        return JSONResponse(status_code=502, content={"error": "arXiv did not answer, try again in a few seconds."})
    finally:
        _state["waiting"] -= 1
