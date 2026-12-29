"""Descriptions of classes and relationships taken from the ontologies that annotate them."""
import json
import logging

from openai import OpenAIError

from llm_provider import OpenModelError, complete
from ontologies import definitions as ontology_definitions


def annotated_entities(classes, names):
    """What to look up in the ontologies for the entries that have any.

    A relationship is annotated on its predicate."""
    entities = {}
    for name in dict.fromkeys(names):
        block = classes.get(name) or {}
        words, kind, source = ontology_definitions.to_words(name), "class", block
        if block.get("is_a") == "Triple":
            slots = block.get("slot_usage") or {}
            source = classes.get((slots.get("predicate") or {}).get("range")) or {}
            pattern = ((source.get("attributes") or {}).get("id") or {}).get("pattern")
            words, kind = ontology_definitions.to_words(pattern or ""), "property"
        ontologies = ontology_definitions.ontology_ids(source)
        if words and ontologies:
            entities[name] = {"words": words, "ontologies": ontologies, "kind": kind}
    return entities


async def describe_from_ontologies(classes, names, provider):
    """Descriptions taken from the ontologies. Entries without a matching term are left out."""
    entities = annotated_entities(classes, names)
    candidates = {name: found for name, found in (await ontology_definitions.find_candidates(entities)).items() if found}
    terms = {name: found[0] for name, found in candidates.items() if found[0].get("exact")}
    uncertain = {name: found for name, found in candidates.items() if name not in terms}
    if uncertain:
        listing = "\n\n".join(
            f"{name} ({entities[name]['words']}). Current description: {(classes[name].get('description') or 'none').strip()}\n"
            + "\n".join(f"- {c['id']} {c['label']}: {c['definition'][:300]}" for c in found)
            for name, found in uncertain.items())
        try:
            choice = json.loads(await complete({
                "model": "gpt-4o-mini",
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": (
                        "You map the classes and relationships of a schema to ontology terms. For each one choose the "
                        "term with the same meaning. A term that is only related, broader or narrower is wrong: "
                        "in that case answer none.")},
                    {"role": "user", "content": listing},
                ],
                "response_format": {"type": "json_schema", "json_schema": {"name": "terms", "schema": {
                    "type": "object",
                    "properties": {name: {"type": "string", "enum": [*(c["id"] for c in found), "none"]}
                                   for name, found in uncertain.items()},
                    "required": list(uncertain),
                }}},
            }, provider=provider))
            for name, found in uncertain.items():
                terms.update({name: c for c in found if c["id"] == choice.get(name)})
        except (OpenModelError, OpenAIError, ValueError, AttributeError) as error:
            logging.warning("Ontology terms not chosen: %r", error)
    return await ontology_definitions.fetch_definitions(terms, entities)
