"""Edits to the `classes` section of a LinkML schema. They change it in place and call no service."""
import json
import re



CORE_CLASSES = {"NamedEntity", "Triple", "RelationshipType", "CompoundExpression",
                "TextWithEntity", "TextWithTriples", "Edge"}


def rename_schema_class(classes, old, new):
    """Rename a class without overwriting an existing class or orphaning children."""
    if not new or new in classes or old not in classes:
        return
    classes[new] = classes.pop(old)
    for block in classes.values():
        if block.get("is_a") == old:
            block["is_a"] = new
        if isinstance(block.get("mixins"), list):
            block["mixins"] = [new if item == old else item for item in block["mixins"]]
        for section in ("attributes", "slot_usage"):
            for field in (block.get(section) or {}).values():
                if isinstance(field, dict) and field.get("range") == old:
                    field["range"] = new


def update_cardinalities(classes, proposed, selected):
    """Apply complete bounds to selected triples, without clearing missing values."""
    for base in selected:
        name = base + "Relationship"
        current = classes.get(name) or {}
        suggestion = proposed.get(name) or {}
        if current.get("is_a") != "Triple" or suggestion.get("is_a") != "Triple":
            continue
        for role in ("subject", "object"):
            old = (current.get("slot_usage") or {}).get(role)
            new = (suggestion.get("slot_usage") or {}).get(role)
            if not isinstance(old, dict) or not isinstance(new, dict):
                continue
            low, high = new.get("minimum_cardinality"), new.get("maximum_cardinality")
            if type(low) is int and type(high) is int and 0 <= low <= high:
                old.update(minimum_cardinality=low, maximum_cardinality=high)


def complete_entity(block, classes):
    """A new endpoint needs a concrete definition and a resolvable parent."""
    if not isinstance(block, dict):
        return False
    parent = block.get("is_a", "NamedEntity")
    if parent != "NamedEntity" and parent not in classes:
        return False
    attributes = block.get("attributes", {})
    if not isinstance(attributes, dict) or not all(isinstance(v, dict) for v in attributes.values()):
        return False
    description = block.get("description")
    return bool(attributes) or (isinstance(description, str) and bool(description.strip()))


def add_associations(classes, proposed, *, associated_with=None):
    """Keep triples together with their predicates and avoid dangling ranges."""
    for name, triple in proposed.items():
        if name in classes or not isinstance(triple, dict) or triple.get("is_a") != "Triple":
            continue
        slots = triple.get("slot_usage") or triple.get("attributes") or {}
        subject, obj, predicate = [
            (slots.get(role) or {}).get("range") for role in ("subject", "object", "predicate")
        ]
        if not all(isinstance(key, str) and key for key in (subject, obj, predicate)):
            continue
        definition = classes.get(predicate, proposed.get(predicate))
        if not isinstance(definition, dict) or definition.get("is_a") != "RelationshipType":
            continue
        endpoints = {subject, obj}
        missing = endpoints.difference(classes)
        if associated_with is not None and associated_with not in endpoints:
            continue
        if not endpoints.intersection(classes) or predicate in endpoints:
            continue
        if any(not complete_entity(proposed.get(key), classes) for key in missing):
            continue
        for key in missing:
            classes[key] = proposed[key]
        classes.setdefault(predicate, definition)
        classes[name] = {**triple, "slot_usage": slots}
        if "slot_usage" not in triple:
            classes[name].pop("attributes", None)


def new_links_between(classes, proposed, selected):
    """Drop suggestions that leave the selection, have no name or repeat a link.

    The remaining triples lose their cardinalities."""
    def link(triple, definitions):
        slots = triple.get("slot_usage") or triple.get("attributes") or {}
        subject, obj, predicate = [
            slot.get("range") if isinstance(slot := slots.get(role), dict) else None
            for role in ("subject", "object", "predicate")
        ]
        if not all(isinstance(key, str) for key in (subject, obj, predicate)):
            return None
        definition = definitions.get(predicate)
        attributes = definition.get("attributes") if isinstance(definition, dict) else None
        identifier = attributes.get("id") if isinstance(attributes, dict) else None
        name = identifier.get("pattern") if isinstance(identifier, dict) else None
        if not isinstance(name, str) or not name.strip():
            return None
        return subject, obj, re.sub(r"[\W_]+", " ", name).strip().lower()

    # An existing predicate takes precedence over a proposed one with its name.
    definitions = {**proposed, **classes}
    seen = {link(block, classes) for block in classes.values()
            if isinstance(block, dict) and block.get("is_a") == "Triple"}
    kept = {}
    for name, block in proposed.items():
        if not isinstance(block, dict) or block.get("is_a") != "Triple":
            kept[name] = block
            continue
        key = link(block, definitions)
        if key is None or key in seen or key[0] == key[1] or not {key[0], key[1]} <= selected:
            continue
        seen.add(key)
        # Models guess bounds poorly: leave new links unconstrained.
        field = "slot_usage" if block.get("slot_usage") else "attributes"
        slots = {
            role: {k: v for k, v in slot.items() if k not in ("minimum_cardinality", "maximum_cardinality")}
            if role in ("subject", "object") else slot
            for role, slot in block[field].items()
        }
        kept[name] = {**block, field: slots}
    return kept


def class_parents(classes, name):
    block = classes.get(name) or {}
    mixins = block.get("mixins")
    parents = [block.get("is_a"), *(mixins if isinstance(mixins, list) else [mixins])]
    return [parent for parent in parents if isinstance(parent, str) and parent in classes]


def class_ancestors(classes, name):
    found, pending = set(), class_parents(classes, name)
    while pending:
        current = pending.pop()
        if current not in found:
            found.add(current)
            pending += class_parents(classes, current)
    return found


def shareable_attributes(classes, selected):
    """Attributes that each selected class declares itself, with their type.

    Classes that inherit from another selected one are left out, because they
    already receive its attributes; so are redefinitions of inherited attributes."""
    result = {}
    for name in dict.fromkeys(selected):
        block = classes.get(name)
        ancestors = class_ancestors(classes, name)
        if not isinstance(block, dict) or block.get("is_a") in CORE_CLASSES - {"NamedEntity"} or ancestors & set(selected):
            continue
        inherited = {key for ancestor in ancestors for key in (classes[ancestor] or {}).get("attributes") or {}}
        result[name] = {
            key: json.dumps([definition.get("range") or "string", bool(definition.get("multivalued")),
                             bool(definition.get("unique_values")), definition.get("array"),
                             definition.get("pattern")], sort_keys=True)
            for key, definition in (block.get("attributes") or {}).items()
            if isinstance(definition, dict) and key not in inherited
        }
    return result


def shared_attribute_groups(attributes):
    """List (attribute, classes) for each attribute with one type in two or more classes."""
    groups = {}
    for name, own in attributes.items():
        for key, signature in own.items():
            groups.setdefault((key, signature), []).append(name)
    return [(key, names) for (key, _), names in groups.items() if len(names) > 1]


def extract_superclass(classes, proposal, attributes):
    """Move the attributes shared by the proposed subclasses to a new superclass.

    The model only chooses: definitions come from the schema. A subclass keeps
    its own attribute when it is stricter than the one in the superclass."""
    children = [name for name in dict.fromkeys(proposal["subclasses"]) if name in attributes]
    if len(children) < 2:
        raise ValueError("No valid subclasses")
    first = attributes[children[0]]
    shared = [key for key in first if all(attributes[name].get(key) == first[key] for name in children)]
    shared = [key for key in shared if key in proposal["attributes"]] or shared
    words = re.findall(r"[^\W_]+", proposal["name"])
    if not shared or not words:
        raise ValueError("No shared attributes")
    name = "".join(word[0].upper() + word[1:] for word in words)
    while name in classes or name in CORE_CLASSES:
        name = "Base" + name

    # YAML aliases can make classes share a block: edit copies.
    for child in children:
        classes[child] = {**classes[child], "attributes": dict(classes[child]["attributes"])}

    moved = {}
    for key in shared:
        definitions = [classes[child]["attributes"][key] for child in children]
        # The weakest rule holds for every subclass.
        rules = {rule: all(definition.get(rule) for definition in definitions) for rule in ("required", "identifier")}
        description = next((d["description"] for d in definitions if d.get("description")), "")
        moved[key] = {**definitions[0], "description": description, **rules}
        for child, definition in zip(children, definitions):
            if all(bool(definition.get(rule)) == value for rule, value in rules.items()):
                del classes[child]["attributes"][key]

    # A parent common to all the subclasses becomes the parent of the superclass.
    parents = {classes[child].get("is_a") or "NamedEntity" for child in children}
    common = parents.pop() if len(parents) == 1 else "NamedEntity"
    for child in children:
        block = classes[child]
        if (block.get("is_a") or "NamedEntity") in ("NamedEntity", common):
            block["is_a"] = name
        else:
            mixins = block.get("mixins") or []
            block["mixins"] = [*(mixins if isinstance(mixins, list) else [mixins]), name]
    classes[name] = {"abstract": True, "is_a": common, "description": proposal["description"].strip(),
                     "attributes": moved}


GUIDELINE_OPERATIONS = ("GenerateClassGuidelines", "GenerateRelationshipGuidelines",
                        "GenerateSubschemaGuidelines", "GenerateSchemaGuidelines")

SCHEMA_GUIDELINES = {"entities": "general_entity_annotation_rules", "relations": "general_relation_annotation_rules"}


def guideline_targets(operation, classes, selected_classes, selected_associations):
    """What to write guidelines for: schema entries, or the keys of SCHEMA_GUIDELINES."""
    if operation == "GenerateSchemaGuidelines":
        kinds = [(block or {}).get("is_a") or "NamedEntity" for block in classes.values()]
        return [key for key, present in (
            ("entities", any(kind not in CORE_CLASSES - {"NamedEntity"} for kind in kinds)),
            ("relations", "Triple" in kinds),
        ) if present]
    associations = [name + "Relationship" for name in selected_associations]
    names = {
        "GenerateClassGuidelines": selected_classes[:1],
        "GenerateRelationshipGuidelines": associations[:1],
    }.get(operation, [*selected_classes, *associations])
    # Abstract classes have no mentions of their own to extract.
    return [name for name in dict.fromkeys(names) if name in classes and not (classes[name] or {}).get("abstract")]


def apply_guidelines(schema, targets, reply):
    """Store each text on one line, as the editor shows it."""
    for target in targets:
        lines = [re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line) for line in reply[target].splitlines()]
        text = re.sub(r"^(?:annotation_rules|guidelines):\s*(?:[>|]-?\s+)?", "", " ".join(" ".join(lines).split()), flags=re.I)
        if len(text) > 1 and text[0] == text[-1] and text[0] in "\"'":
            text = text[1:-1].strip()
        if not text:
            raise ValueError("Empty guidelines")
        if target in SCHEMA_GUIDELINES:
            schema[SCHEMA_GUIDELINES[target]] = text
        else:
            block = schema["classes"][target] or {}
            schema["classes"][target] = {**block, "annotations": {**(block.get("annotations") or {}), "annotation_rules": text}}
