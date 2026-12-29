"""What the model reads about the schema: only what the operation involves, so that the prompt stays short.

The selection is complete, its surroundings take one line each, and of the rest there are only the names.
Limits are in characters: about 4 for each token, and the window of the open model has 32768 tokens."""
import re

import yaml

from .schema_edits import CORE_CLASSES, SCHEMA_GUIDELINES, class_ancestors, class_parents, entity_names, is_entity

MAX_COMPLETE = 36_000  # entries as YAML
MAX_LINES = 20_000     # each list of entries that take one line
MAX_NAMES = 6_000
MAX_DESCRIPTION = 200

ROLES = ("subject", "object", "predicate")


def clip(text, length=MAX_DESCRIPTION):
    text = " ".join(str(text or "").split())
    return text if len(text) <= length else text[:length].rstrip() + "…"


def is_triple(block):
    return (block or {}).get("is_a") == "Triple"


def triple_ends(block):
    slots = block.get("slot_usage") or {}
    return [(slots.get(role) or {}).get("range") for role in ("subject", "object")]


def predicate_class(block):
    return ((block.get("slot_usage") or {}).get("predicate") or {}).get("range")


# One line for each entry

def attribute_list(section):
    fields = [f"{key} ({(field or {}).get('range') or 'string'})" for key, field in (section or {}).items() if key not in ROLES]
    return f" [{', '.join(fields)}]" if fields else ""


def class_line(classes, name, *, attributes=True):
    block = classes[name] or {}
    parents = [item for item in [block.get("is_a"), *(block.get("mixins") or [])] if item and item not in CORE_CLASSES]
    return (name + (f", a kind of {' and '.join(parents)}" if parents else "")
            + (attribute_list(block.get("attributes")) if attributes else "")
            + (f": {clip(block['description'])}" if block.get("description") else ""))


def relationship_line(classes, name, *, attributes=True):
    block = classes[name]
    subject, target = triple_ends(block)
    predicate = predicate_class(block)
    pattern = (((classes.get(predicate) or {}).get("attributes") or {}).get("id") or {}).get("pattern")
    return f"{subject} - {pattern or predicate} - {target}" + (attribute_list(block.get("slot_usage")) if attributes else "")


def details(classes, name):
    """What the operations on many entries read, besides the line of each one."""
    block, result = classes[name] or {}, []
    annotated = block
    if is_triple(block):
        annotated = classes.get(predicate_class(block)) or {}
        for role in ("subject", "object"):
            slot = (block.get("slot_usage") or {}).get(role) or {}
            if "minimum_cardinality" in slot or "maximum_cardinality" in slot:
                result.append(f"{role} {slot.get('minimum_cardinality', 0)}..{slot.get('maximum_cardinality', 'N')}")
        if block.get("description"):
            result.append(clip(block["description"]))
    for source, key, label in ((annotated, "annotators", "ontologies"), (block, "prompt.examples", "examples"),
                               (block, "annotation_rules", "guidelines")):
        if (source.get("annotations") or {}).get(key):
            result.append(f"{label}: {clip(source['annotations'][key])}")
    return f" ({'; '.join(result)})" if result else ""


def bullets(title, lines):
    kept, size = [], 0
    for line in lines:
        size += len(line) + 3
        if size > MAX_LINES:
            kept.append(f"- and {len(lines) - len(kept)} more")
            break
        kept.append(f"- {line}")
    return [title, *kept] if kept else []


# Parts of a context: lists of lines

def about_schema(schema):
    lines = []
    if schema.get("title"):
        lines.append(f"Schema: {clip(schema['title'])}")
    if schema.get("description"):
        lines.append(f"About: {clip(schema['description'], 500)}")
    if schema.get("enums"):
        lines.append("Enumerations that an attribute can use as range: " + clip(", ".join(schema["enums"]), 1000))
    return lines


def without_empty(value):
    if not isinstance(value, dict):
        return value
    cleaned = {key: without_empty(item) for key, item in value.items()}
    return {key: item for key, item in cleaned.items() if item not in (None, "", [], {})}


def complete_entries(edit, selected):
    """The selected entries with the ends of the relationships and the ancestors of the classes, as YAML.

    Return the lines, the names of all the entries in them, and the classes among these that are at the centre."""
    classes = edit.blocks
    selected = [name for name in dict.fromkeys(selected) if name in classes]
    links = [name for name in selected if is_triple(classes[name])]
    centre = [name for name in dict.fromkeys([*selected, *(end for name in links for end in triple_ends(classes[name]))])
              if name in classes and name not in links]
    # The most important first: if there is no room for all, the last ones take one line.
    names = [item for name in selected for item in ([name, predicate_class(classes[name])] if name in links else [name])]
    names += centre + [ancestor for name in centre for ancestor in sorted(class_ancestors(classes, name))]
    names = [name for name in dict.fromkeys(names) if name in classes and name not in CORE_CLASSES]

    complete, short, size = {}, [], 0
    for name in names:
        block = without_empty(classes[name] or {})
        size += len(yaml.safe_dump({name: block}, sort_keys=False, allow_unicode=True))
        if size <= MAX_COMPLETE:
            complete[name] = block
        elif block.get("is_a") != "RelationshipType":
            short.append(name)
    edit.partial = set(classes) - set(complete)
    lines = ["What the request is about:", yaml.safe_dump(
        {"classes": complete}, sort_keys=False, allow_unicode=True, width=1000).strip()] if complete else []
    lines += bullets("Also involved:", [
        (f"{name}: {relationship_line(classes, name)}" if is_triple(classes[name]) else class_line(classes, name))
        + details(classes, name) for name in short])
    return lines, set(names), set(centre)


def surroundings(classes, shown, centre):
    """What is linked to the classes at the centre, and the names of everything else."""
    parents = {parent for name in centre for parent in class_parents(classes, name)}
    links = [name for name, block in classes.items()
             if is_triple(block) and name not in shown and centre & set(triple_ends(block))]
    near = {end for name in links for end in triple_ends(classes[name])}
    near |= {name for name in classes if (centre | parents) & set(class_parents(classes, name))}
    hidden = [name for name in entity_names(classes) if name not in shown]
    others = [name for name in hidden if name not in near]
    return [
        *bullets("Their other relationships:", [relationship_line(classes, name, attributes=False) for name in links]),
        *bullets("Classes around them:", [class_line(classes, name, attributes=False) for name in hidden if name in near]),
        *(["Names of the other classes of the schema: " + clip(", ".join(others), MAX_NAMES)] if others else [])]


def outline(classes):
    """All the classes and relationships, one line each. In the largest schemas they lose the attributes, then the rest."""
    def fit(*versions):
        return next((lines for lines in versions if sum(len(line) + 3 for line in lines) <= MAX_LINES), versions[-1])
    names = entity_names(classes)
    links = [name for name, block in classes.items() if is_triple(block)]
    return [
        *bullets("Classes:", fit([class_line(classes, name) for name in names],
                                 [class_line(classes, name, attributes=False) for name in names], names)),
        *bullets("Relationships:", fit([relationship_line(classes, name) for name in links],
                                       [relationship_line(classes, name, attributes=False) for name in links]))]


def named_in(text, classes):
    """The classes that a request names, and the relationships between them."""
    words = {word.lower() for word in re.findall(r"\w+", text)}
    names = [name for name in entity_names(classes) if name.lower() in words]
    return names + [name for name, block in classes.items() if is_triple(block) and set(triple_ends(block)) <= set(names)]


# Contexts of the operations

def selection_context(edit):
    lines, shown, centre = complete_entries(edit, edit.classes + edit.relationships)
    return "\n".join([*about_schema(edit.schema), *lines, *surroundings(edit.blocks, shown, centre)])


def outline_context(edit):
    rules = [f"Current guidelines for {kind}: {edit.schema[key]}" for kind, key in SCHEMA_GUIDELINES.items() if edit.schema.get(key)]
    return "\n".join([*about_schema(edit.schema), *rules, *outline(edit.blocks)])


def changes_context(edit):
    """The whole schema if it is short, otherwise an outline and, complete, what the request names."""
    text = yaml.safe_dump(edit.schema, sort_keys=False, allow_unicode=True, width=1000)
    if len(text) <= MAX_COMPLETE:
        return "Current schema:\n" + text
    lines, _, _ = complete_entries(edit, [*edit.classes, *edit.relationships, *named_in(edit.request, edit.blocks)])
    return "\n".join([
        *about_schema(edit.schema), *lines, "The whole schema, in short:", *outline(edit.blocks),
        "Of the entries that you see only in short, output only the keys and the attributes that you add or change: "
        "the others stay as they are."])
