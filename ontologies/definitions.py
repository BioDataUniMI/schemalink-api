"""Find what a class or relationship means in the ontologies that annotate it."""
from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, Dict, List
from urllib.parse import quote

import httpx

from .config import OLS4_BASE
from .service import load_custom_ontologies

logger = logging.getLogger("uvicorn.ontologies.definitions")

SEARCH_URL = OLS4_BASE.replace("/ontologies", "/search")
FIELDS = "iri,label,obo_id,short_form,description,exact_synonyms,ontology_name,is_defining_ontology"
MAX_CANDIDATES = 8
MAX_REQUESTS = 8  # at the same time
# OLS sometimes stalls on a request that a second attempt serves at once.
ATTEMPTS = (6, 12)  # seconds
_cache: Dict[Any, Any] = {}
CACHE_SIZE = 2000


async def _get(client: httpx.AsyncClient, url: str, **params) -> Dict[str, Any]:
    key = (url, tuple(sorted(params.items())))
    if key in _cache:
        return _cache[key]
    for attempt, timeout in enumerate(ATTEMPTS, 1):
        try:
            response = await client.get(url, params=params, timeout=timeout)
            response.raise_for_status()
            result = response.json()
            break
        except httpx.HTTPStatusError as error:
            if error.response.status_code < 500 or attempt == len(ATTEMPTS):
                raise
        except httpx.TransportError:
            if attempt == len(ATTEMPTS):
                raise
    if len(_cache) >= CACHE_SIZE:
        _cache.clear()
    _cache[key] = result
    return result


def to_words(name: str) -> str:
    """BiologicalProcess, biological_process -> biological process"""
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", name)
    return " ".join(re.findall(r"[^\W_]+", name)).lower()


def ontology_ids(block: Dict[str, Any]) -> List[str]:
    """OLS identifiers of the ontologies that annotate a LinkML class."""
    annotators = (block.get("annotations") or {}).get("annotators") or ""
    ids = re.findall(r"obo:([a-z0-9_]+)\s*(?:,|$)", str(annotators).lower())
    ids += [str(prefix).lower() for prefix in block.get("id_prefixes") or []]
    # Databases added by hand, such as DrugBank, are not in OLS.
    custom = {str(ontology.get("id", "")).lower() for ontology in load_custom_ontologies()}
    return [oid for oid in dict.fromkeys(ids) if oid not in custom]


def pick_definition(descriptions: List[str] | None, citations: List[Dict[str, Any]] | None = None) -> str:
    """OLS lists editor notes before the definition; the citation, if any, is the definition."""
    texts = [c.get("definition") for c in citations or []] or list(reversed(descriptions or []))
    return next((" ".join(text.split()) for text in texts if isinstance(text, str) and text.strip()), "")


def to_candidate(term: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": term.get("obo_id") or term.get("short_form") or term["iri"],
        "iri": term["iri"],
        "label": term.get("label") or "",
        "synonyms": term.get("exact_synonyms") or [],
        "ontology": term.get("ontology_name") or "",
        "defining": term.get("is_defining_ontology", True),
        "definition": pick_definition(term.get("description")),
    }


def exact_match(words: str, ontologies: List[str], candidates: List[Dict[str, Any]]) -> Dict[str, Any] | None:
    """Prefer names to synonyms, then the order of the annotations."""
    ranked = sorted(candidates, key=lambda c: (
        not c["defining"], ontologies.index(c["ontology"]) if c["ontology"] in ontologies else len(ontologies)))
    for names in (lambda c: [c["label"]], lambda c: c["synonyms"]):
        for candidate in ranked:
            if words in map(to_words, names(candidate)):
                return candidate
    return None


async def _search(client: httpx.AsyncClient, words: str, ontologies: List[str], kind: str, exact: bool) -> List[Dict[str, Any]]:
    result = await _get(client, SEARCH_URL, **{
        "q": words, "ontology": ",".join(ontologies), "type": kind, "queryFields": "label,synonym",
        "exact": str(exact).lower(), "rows": MAX_CANDIDATES, "fieldList": FIELDS,
    })
    # An imported term may be defined only in the ontology it comes from.
    return [c for c in map(to_candidate, result["response"]["docs"]) if c["definition"] or not c["defining"]]


async def _definition(client: httpx.AsyncClient, candidate: Dict[str, Any], kind: str) -> str:
    source = candidate["ontology"] if candidate["defining"] else re.split(r"[:_]", candidate["id"])[0].lower()
    path = "terms" if kind == "class" else "properties"
    iri = quote(quote(candidate["iri"], safe=""), safe="")
    try:
        term = await _get(client, f"{OLS4_BASE}/{source}/{path}/{iri}")
        return pick_definition(term.get("description"), term.get("obo_definition_citation")) or candidate["definition"]
    except (httpx.HTTPError, ValueError):
        return candidate["definition"]


async def _gather(tasks: Dict[str, Any], default) -> Dict[str, Any]:
    """Without an answer from OLS the description is left to the model."""
    async def run(name, task):
        try:
            return await task
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
            logger.warning("Ontology lookup failed for %s: %r", name, error)
            return default
    return dict(zip(tasks, await asyncio.gather(*(run(name, task) for name, task in tasks.items()))))


async def find_candidates(entities: Dict[str, Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """Terms that may match each entity ({"words", "ontologies", "kind"}).

    A single candidate marked "exact" is returned when the name matches."""
    async with httpx.AsyncClient() as client:
        async def find(entity):
            for exact in (True, False):
                found = await _search(client, **entity, exact=exact)
                match = exact_match(entity["words"], entity["ontologies"], found)
                if match:
                    return [{**match, "exact": True}]
            return [c for c in found if c["definition"]]
        return await _gather({name: find(entity) for name, entity in entities.items()}, [])


async def find_term_ids(relations: List[Dict[str, Any]]) -> List[str | None]:
    """Identifier of the term with the name of each relation ({"name", "ontologies"}), such as RO:0003303.

    None if its ontologies have no such term, or OLS does not answer."""
    custom = {str(ontology.get("id", "")).lower() for ontology in load_custom_ontologies()}
    limit = asyncio.Semaphore(MAX_REQUESTS)
    async with httpx.AsyncClient() as client:
        async def find(words, ontologies):
            async with limit:
                result = await _get(client, SEARCH_URL, q=words, ontology=",".join(ontologies), type="property",
                                    queryFields="label,synonym", exact="true", rows=MAX_CANDIDATES, fieldList=FIELDS)
            match = exact_match(words, list(ontologies), [to_candidate(term) for term in result["response"]["docs"]])
            term = match["id"].replace("_", ":", 1) if match and ":" not in match["id"] else match and match["id"]
            return term if term and re.fullmatch(r"[A-Za-z][\w.-]*:[\w.-]+", term) else None
        keys = [(to_words(item["name"]), tuple(oid for oid in dict.fromkeys(map(str.lower, item["ontologies"])) if oid not in custom))
                for item in relations]
        found = await _gather({key: find(*key) for key in dict.fromkeys(keys) if all(key)}, None)
    return [found.get(key) for key in keys]


async def fetch_definitions(terms: Dict[str, Dict[str, Any]], entities: Dict[str, Dict[str, Any]]) -> Dict[str, str]:
    """Definition of the term chosen for each entity, followed by its identifier."""
    async with httpx.AsyncClient() as client:
        found = await _gather({name: _definition(client, term, entities[name]["kind"]) for name, term in terms.items()}, "")
    return {name: f"{text} ({terms[name]['id']})" for name, text in found.items() if text}
