"""Apply the reply of the model to the schema, one handler for each kind of operation.

A handler takes the Edit and the reply, and changes `edit.schema` in place. Any ValueError, TypeError,
KeyError, AttributeError, IndexError or YAMLError means that the reply is unusable: the user keeps the
previous schema. Factories return handlers that differ only in what they work on.
"""
import json

import Levenshtein
import yaml

from .schema_edits import (add_associations, apply_guidelines, extract_superclass, new_links_between,
                           rename_schema_class, update_cardinalities)

ROLES = ("subject", "object", "predicate")
MAX_NAME_LENGTH = 50

# What a handler works on: (first selected entry, section that holds its attributes)
CLASS = (lambda edit: edit.classes[0], "attributes")
RELATIONSHIP = (lambda edit: edit.relationships[0], "slot_usage")
PREDICATE = (lambda edit: edit.predicates[0], "attributes")


# Reading the reply

def proposed_blocks(reply):
    """Models return either a schema or its classes only."""
    data = yaml.safe_load(reply)
    return data.get("classes", data)


def proposed_links(reply):
    blocks = proposed_blocks(reply)
    return blocks.get("relationships", blocks)


def pairs(reply):
    return json.loads(reply).get("pairs", [])


def split_list(text):
    return sorted({item.strip() for item in text.split(", ") if item.strip()})


# New classes and relationships

def add_similar_classes(edit, reply):
    for name, block in proposed_blocks(reply).items():
        if name not in edit.blocks and block.get("is_a") not in ("Triple", "RelationshipType", "CompoundExpression"):
            edit.blocks[name] = block


def add_similar_associations(edit, reply):
    add_associations(edit.blocks, proposed_links(reply))


def add_associated_class(edit, reply):
    add_associations(edit.blocks, proposed_links(reply), associated_with=edit.classes[0])


def suggest_relationships(edit, reply):
    selected = set(edit.classes) & set(edit.blocks)
    add_associations(edit.blocks, new_links_between(edit.blocks, proposed_links(reply), selected))


def add_parent(edit, reply):
    child, proposed = edit.classes[0], proposed_blocks(reply)
    parent = proposed.get(child, {}).get("is_a")
    if parent != "NamedEntity" and parent in proposed and parent not in edit.blocks:
        edit.blocks[child]["is_a"] = parent
        edit.blocks[parent] = proposed[parent]


def add_child(edit, reply):
    parent, proposed = edit.classes[0], proposed_blocks(reply)
    for name in sorted(set(proposed) - set(edit.blocks)):
        if proposed[name].get("is_a") == parent:
            edit.blocks[name] = proposed[name]
            break


def reify(edit, reply):
    target, proposed = edit.classes[0], proposed_blocks(reply)
    if target in proposed:
        edit.blocks.update({name: block for name, block in proposed.items()
                            if name == target or name not in edit.blocks})


def apply_superclass(edit, reply):
    extract_superclass(edit.blocks, json.loads(reply), edit.shareable)


# Attributes

def add_attributes(kind):
    select, section = kind

    def handler(edit, reply):
        target = select(edit)
        old, new = edit.blocks[target], proposed_blocks(reply).get(target, {})
        own = old.get(section, {})
        attributes = {**own, **new.get(section, {})}
        if kind is RELATIONSHIP:
            attributes.update({role: own.get(role) for role in ROLES})
        edit.blocks[target] = {**old, **new, section: attributes}
    return handler


def combine_descriptions(old, new):
    """Add the new text to the old one, unless they say the same."""
    if not old or not new:
        return old or new
    if Levenshtein.ratio(old, new) > 0.75:
        return old
    start, rest = old.rstrip(".,;:!?"), new.lstrip(" ,.;:!?")
    if rest.lower().startswith(start.lower()):
        return rest
    return (start + (", " if old[-1] in ".,;:!?" else " ") + rest).strip()


def describe_attributes(kind):
    select, section = kind

    def handler(edit, reply):
        target = select(edit)
        old, new = edit.blocks[target] or {}, proposed_blocks(reply).get(target, {}) or {}
        own, proposed = old.get(section, {}) or {}, new.get(section, {}) or {}
        is_relationship = kind is RELATIONSHIP
        attributes = {role: own.get(role) for role in ROLES} if is_relationship else {}
        for name in sorted((own.keys() | proposed.keys()) - attributes.keys()):
            before, after = own.get(name, {}) or {}, proposed.get(name, {}) or {}
            merged = dict(before)
            if not is_relationship:
                merged.update({key: value for key, value in after.items() if key != "description"})
            description = combine_descriptions(
                (before.get("description") or "").strip(), (after.get("description") or "").strip())
            if description:
                merged["description"] = description
            attributes[name] = merged
        edit.blocks[target] = {**old, **new, section: attributes}
    return handler


def rename_attributes(kind):
    """Give each attribute the proposed name whose description is the most similar."""
    select, section = kind

    def handler(edit, reply):
        target = select(edit)
        own = edit.blocks[target].get(section, {})
        proposed = proposed_blocks(reply).get(target, {}).get(section, {})
        if not own or not proposed:
            return

        def descriptions(attributes):
            return {name: definition.get("description", "").strip() for name, definition in attributes.items()
                    if kind is CLASS or name not in ROLES}

        candidates = descriptions(proposed)
        for old_name, old_text in descriptions(own).items():
            best = min(candidates, default=None, key=lambda name: (
                Levenshtein.distance(old_text, candidates[name])
                + Levenshtein.distance(name.lower(), old_name.lower()) * 0.3))
            if best and best not in own:
                own[best] = own.pop(old_name)
    return handler


def rewrite_attribute_descriptions(edit, reply):
    target = edit.classes[0]
    own = edit.blocks[target].get("attributes", {})
    for name, definition in proposed_blocks(reply).get(target, {}).get("attributes", {}).items():
        text = definition.get("description", "").strip()
        if name in own:
            own[name]["description"] = text
    edit.blocks[target]["attributes"] = own


def retype_attributes(kind):
    select, section = kind

    def handler(edit, reply):
        target = select(edit)
        own = edit.blocks[target].get(section, {})
        for name, definition in proposed_blocks(reply).get(target, {}).get(section, {}).items():
            new_range = (definition.get("range") or "").strip()
            if new_range and name in own and (kind is CLASS or name not in ROLES):
                multivalued = definition.get("multivalued", own[name].get("multivalued", False))
                own[name].update(range=new_range, multivalued=bool(multivalued))
        edit.blocks[target][section] = own
    return handler


# Names, descriptions and cardinalities of the selected entry

def rename_class(edit, reply):
    if len(reply) < MAX_NAME_LENGTH:
        rename_schema_class(edit.blocks, edit.classes[0], "".join(reply.split()))


def set_predicate_name(block, name):
    block.setdefault("attributes", {}).setdefault("id", {})["pattern"] = name


def rename_relationship(edit, reply):
    predicate = edit.predicates[0]
    if len(reply) < MAX_NAME_LENGTH and predicate in edit.blocks:
        set_predicate_name(edit.blocks[predicate], reply)


def set_description(kind):
    select, _ = kind

    def handler(edit, reply):
        edit.blocks[select(edit)]["description"] = reply
    return handler


def annotate_description(kind, *, max_similarity):
    """Replace the description only if the new one is different enough."""
    select, _ = kind

    def handler(edit, reply):
        block = edit.blocks[select(edit)]
        if Levenshtein.ratio(block.get("description", "").strip(), reply) <= max_similarity:
            block["description"] = reply
    return handler


def fix_cardinality(edit, reply):
    update_cardinalities(edit.blocks, proposed_blocks(reply), edit.associations[:1])


def fix_cardinalities(edit, reply):
    update_cardinalities(edit.blocks, proposed_blocks(reply), edit.associations)


# Ontologies ("annotators") and examples ("prompt.examples"), stored as text separated by commas

def set_annotation(block, key, values):
    if values:
        if block.get("annotations") is None:
            block["annotations"] = {}
        block["annotations"][key] = ", ".join(values)


def add_annotation(kind, key):
    select, _ = kind

    def handler(edit, reply):
        block = edit.blocks[select(edit)]
        old = block.get("annotations", {}).get(key, "")
        old = {item.strip() for item in old.split(",") if item.strip()} if isinstance(old, str) else set()
        set_annotation(block, key, sorted(old | set(split_list(reply))))
    return handler


def replace_annotation(kind, key):
    select, _ = kind

    def handler(edit, reply):
        set_annotation(edit.blocks.setdefault(select(edit), {}), key, split_list(reply))
    return handler


# Several entries at once: the reply is a list of pairs (entry, value)

def annotate_descriptions(edit, reply):
    for pair in pairs(reply):
        name = pair["class_or_relationship_name"]
        if name not in edit.blocks or name not in edit.classes + edit.relationships:
            continue
        new = pair["description"].strip()
        old = (edit.blocks[name] or {}).get("description", "").strip()
        if new and (not old or Levenshtein.ratio(old, new) <= 0.9):
            edit.blocks[name]["description"] = f"{old}. {new}" if old else new


def replace_descriptions(edit, reply):
    for pair in pairs(reply):
        name = pair.get("class_or_relationship_name")
        if name in edit.classes + edit.relationships:
            edit.blocks[name]["description"] = pair.get("description", "").strip()


def add_annotations(field, key):
    def handler(edit, reply):
        # Ontologies annotate the predicate of a relationship, examples the relationship itself.
        on_predicate = key == "annotators"
        names = edit.classes + (edit.predicates if on_predicate else edit.relationships)
        predicates = dict(zip(edit.relationships, edit.predicates)) if on_predicate else {}
        for pair in pairs(reply):
            name = pair["class_or_relationship_name"]
            name = predicates.get(name, name)
            if name not in names or name not in edit.blocks:
                continue
            block = edit.blocks[name]
            old = block.get("annotations", {}).get(key, "").strip()
            new = pair[field].strip()
            if new:
                values = [*(old.split(", ") if old else []), *new.split(", ")]
                set_annotation(block, key, list(dict.fromkeys(value.strip() for value in values)))
    return handler


def replace_annotations(field, key):
    def handler(edit, reply):
        names = edit.classes + (edit.predicates if key == "annotators" else edit.relationships)
        for pair in pairs(reply):
            name, values = pair.get("class_or_relationship_name"), split_list(pair.get(field, ""))
            if values and name in names:
                set_annotation(edit.blocks[name], key, values)
    return handler


def rename_entries(edit, reply):
    predicates = edit.predicates
    for pair in pairs(reply):
        old, new = pair.get("class_or_predicate_old_name"), pair.get("class_or_predicate_new_name", "").strip()
        if old in edit.classes:
            rename_schema_class(edit.blocks, old, "".join(word[:1].upper() + word[1:] for word in new.split()))
        elif old in predicates and old in edit.blocks and new:
            set_predicate_name(edit.blocks[old], new)


# Guidelines

def write_guideline(edit, reply):
    apply_guidelines(edit.schema, edit.targets, {edit.targets[0]: reply})


def write_guidelines(edit, reply):
    apply_guidelines(edit.schema, edit.targets, json.loads(reply))
