"""Edits to the `classes` section of a LinkML schema. They change it in place and call no service."""
import json
import re


CORE_CLASSES = {"NamedEntity", "Triple", "RelationshipType", "CompoundExpression",
                "TextWithEntity", "TextWithTriples", "Edge"}
TERM_ID = re.compile(r"[A-Za-z][\w.-]*:[\w.-]+")  # RO:0003303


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


def relation_name(definition):
    """The name of the relation that a predicate class stands for, or None.

    It is attributes.id.equals_string, next to the identifier of the ontology term in attributes.id.pattern.
    Older schemas, and the examples given to the models, have the name in the pattern."""
    attributes = definition.get("attributes") if isinstance(definition, dict) else None
    identifier = attributes.get("id") if isinstance(attributes, dict) else None
    if not isinstance(identifier, dict):
        return None
    name, pattern = identifier.get("equals_string"), identifier.get("pattern")
    if isinstance(pattern, str) and pattern.strip() and not (name and TERM_ID.fullmatch(pattern.strip())):
        name = pattern
    return name if isinstance(name, str) and name.strip() else None


def update_predicates(classes, original):
    """Write every relation name in equals_string, and keep only the term identifiers that the original schema
    gives to the same name: models invent them, and a new name needs another one. Return whether anything changed."""
    def identifier(block):
        return (block.get("attributes") or {}).get("id") or {}

    def is_predicate(block):
        return isinstance(block, dict) and block.get("is_a") == "RelationshipType" and relation_name(block)
    known = {(relation_name(block), identifier(block).get("pattern")) for block in original.values() if is_predicate(block)}
    changed = False
    for block in classes.values():
        if not is_predicate(block):
            continue
        old, name = identifier(block), relation_name(block)
        new = {key: value for key, value in old.items() if key not in ("pattern", "equals_string")}
        pattern = old.get("pattern")
        if pattern != name and (name, pattern) in known and TERM_ID.fullmatch(str(pattern)):
            new["pattern"] = pattern
        new["equals_string"] = name
        if new != old:
            block["attributes"] = {**block["attributes"], "id": new}
            changed = True
    return changed


def link_key(triple, definitions):
    """What a triple states: (subject, object, relation name). None if it is incomplete or has no name."""
    slots = triple.get("slot_usage") or triple.get("attributes") or {}
    subject, obj, predicate = [
        slot.get("range") if isinstance(slot := slots.get(role), dict) else None
        for role in ("subject", "object", "predicate")
    ]
    if not all(isinstance(key, str) for key in (subject, obj, predicate)):
        return None
    name = relation_name(definitions.get(predicate))
    if name is None:
        return None
    return subject, obj, re.sub(r"[\W_]+", " ", name).strip().lower()


def new_links_between(classes, proposed, selected):
    """Drop suggestions that leave the selection, have no name or repeat a link.

    The remaining triples lose their cardinalities."""
    # An existing predicate takes precedence over a proposed one with its name.
    definitions = {**proposed, **classes}
    seen = {link_key(block, classes) for block in classes.values()
            if isinstance(block, dict) and block.get("is_a") == "Triple"}
    kept = {}
    for name, block in proposed.items():
        if not isinstance(block, dict) or block.get("is_a") != "Triple":
            kept[name] = block
            continue
        key = link_key(block, definitions)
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


def is_entity(block):
    """Whether a class of the schema is a class for the user too, and not part of a relationship."""
    return isinstance(block, dict) and block.get("is_a") not in CORE_CLASSES - {"NamedEntity"}


def entity_names(classes):
    return [name for name, block in classes.items() if name not in CORE_CLASSES and is_entity(block)]


def redirect_references(classes, names, target):
    """Make what refers to any of these classes refer to the target instead. None: to nothing."""
    for name, block in classes.items():
        if not isinstance(block, dict):
            continue
        if block.get("is_a") in names:
            block["is_a"] = target if target and target != name else "NamedEntity"
        if isinstance(block.get("mixins"), list):
            mixins = [target if item in names else item for item in block["mixins"]]
            block["mixins"] = [item for item in dict.fromkeys(mixins) if item and item not in (name, block.get("is_a"))]
        for section in ("attributes", "slot_usage"):
            for field in (block.get(section) or {}).values():
                if isinstance(field, dict) and field.get("range") in names:
                    field["range"] = target or "string"


def remove_relationship(classes, name):
    """Remove a triple, and its predicate when no other triple uses it."""
    def predicate(block):
        slot = ((block or {}).get("slot_usage") or {}).get("predicate")
        return slot.get("range") if isinstance(slot, dict) else None
    used = predicate(classes.pop(name))
    if used in classes and not any(predicate(block) == used for block in classes.values()):
        del classes[used]


def remove_class(classes, name):
    """Remove a class with its relationships. Its children move to its parent."""
    for other, block in list(classes.items()):
        if isinstance(block, dict) and block.get("is_a") == "Triple":
            slots = block.get("slot_usage") or {}
            if name in [(slots.get(role) or {}).get("range") for role in ("subject", "object")]:
                remove_relationship(classes, other)
    parent = (classes.pop(name) or {}).get("is_a")
    for block in classes.values():
        if isinstance(block, dict) and block.get("is_a") == name:
            block["is_a"] = parent if parent in classes else "NamedEntity"
    redirect_references(classes, {name}, None)


def merge_deep(old, new):
    """The new values over the old ones, at any depth."""
    if not isinstance(old, dict) or not isinstance(new, dict):
        return new
    return {**old, **{key: merge_deep(old.get(key), value) for key, value in new.items()}}


def apply_changes(classes, proposal, partial=frozenset()):
    """Apply the changes that a model lists instead of rewriting the whole schema.

    The proposal has the new and changed classes, and the names to rename and remove. Of the classes in `partial`
    the model has not seen everything, so what it leaves out stays."""
    if not isinstance(proposal, dict):
        raise ValueError("Not a list of changes")
    known = ("classes", "rename", "remove")
    blocks = proposal.get("classes") or ({} if any(key in proposal for key in known) else proposal)
    for old, new in (proposal.get("rename") or {}).items():
        if old not in CORE_CLASSES and isinstance(new, str):
            rename_schema_class(classes, old, new)
    removed = {name: link_key(classes[name] or {}, classes) for name in proposal.get("remove") or []
               if name in classes and name not in CORE_CLASSES}
    for name in removed:
        if name in classes:
            is_triple = (classes[name] or {}).get("is_a") == "Triple"
            (remove_relationship if is_triple else remove_class)(classes, name)

    # Models also repeat what they remove. Only a relationship that now states something else replaces the old one.
    def is_repeated(name, block):
        kind = block.get("is_a")
        return name in removed and kind != "RelationshipType" and (
            kind != "Triple" or link_key(block, {**classes, **blocks}) in (None, removed[name]))
    blocks = {name: block for name, block in blocks.items() if isinstance(block, dict) and not is_repeated(name, block)}

    # A triple needs its predicate and both its classes.
    defined = set(classes) | set(blocks)
    stated = {link_key(block, classes) for block in classes.values()
              if isinstance(block, dict) and block.get("is_a") == "Triple"}
    for name, block in blocks.items():
        if name in CORE_CLASSES:
            continue
        current = classes.get(name)
        if current and name in partial:
            block = merge_deep(current, block)
        if block.get("is_a") == "Triple":
            slots = {**((current or {}).get("slot_usage") or {}), **(block.get("slot_usage") or block.get("attributes") or {})}
            ranges = [(slots.get(role) or {}).get("range") for role in ("subject", "object", "predicate")]
            if any(item not in defined for item in ranges):
                continue
            if current is None and link_key({"slot_usage": slots}, {**blocks, **classes}) in stated - {None}:
                continue
            block = {**{key: value for key, value in block.items() if key != "attributes"}, "slot_usage": slots}
        if current is not None:
            # Models leave out what they do not change.
            merged = {**current, **block}
            if isinstance(current.get("annotations"), dict):
                merged["annotations"] = {**current["annotations"], **(block.get("annotations") or {})}
            block = merged
        if block.get("is_a") is not None and block["is_a"] not in defined | CORE_CLASSES:
            block = {**block, "is_a": "NamedEntity"}
        classes[name] = block
    used = {(((block or {}).get("slot_usage") or {}).get("predicate") or {}).get("range") for block in classes.values()} if removed else ()
    for name in removed:
        if name not in used and (classes.get(name) or {}).get("is_a") == "RelationshipType":
            del classes[name]


def repair_changes(classes, original):
    """Undo what an operation cannot leave behind: classes without a valid parent, in a circle of parents, or
    relationships without one of their parts. Problems that were already in the original schema stay.

    Raise ValueError if an entry cannot be read."""
    changed = {name for name, block in classes.items() if name not in original or original[name] != block}
    for name in changed:
        block = classes[name] = classes[name] if classes[name] is not None else {}
        if not isinstance(block, dict) or not all(isinstance(block.get(key) or {}, dict) for key in ("attributes", "slot_usage", "annotations")):
            raise ValueError(f"Unreadable entry: {name}")

    def restore_parents(name):
        old = original.get(name) or {}
        for key in ("is_a", "mixins"):
            classes[name].pop(key, None)
            if key in old:
                classes[name][key] = old[key]
        if classes[name].get("is_a", "NamedEntity") not in set(classes) | CORE_CLASSES:
            classes[name]["is_a"] = "NamedEntity"

    for name in changed:
        parent = classes[name].get("is_a")
        if parent is not None and (not isinstance(parent, str) or parent not in set(classes) | CORE_CLASSES):
            restore_parents(name)
    in_circle = {name for name in original if name in class_ancestors(original, name)}
    # Restoring one class can be enough for the others.
    for name in sorted(changed - in_circle):
        if name in class_ancestors(classes, name):
            restore_parents(name)

    for name in changed:
        block = classes.get(name) or {}
        if block.get("is_a") != "Triple":
            continue
        old = (original.get(name) or {}).get("slot_usage") or {}
        slots = block.get("slot_usage") or {}

        def is_valid(slot):
            return isinstance(slot, dict) and isinstance(slot.get("range"), str) and slot["range"] in classes
        for role in ("subject", "object", "predicate"):
            if not is_valid(slots.get(role)) and is_valid(old.get(role)):
                slots = {**slots, role: old[role]}
        if all(is_valid(slots.get(role)) for role in ("subject", "object", "predicate")):
            block["slot_usage"] = slots
        elif name not in original:
            del classes[name]


def same_names(names):
    """Pairs of names that differ only by case, separators or a word that adds no meaning."""
    first = {}
    for name in names:
        key = re.sub(r"[\W_]+", "", re.sub(r"(?<=.)(?:Entity|Class|Concept|Object)$", "", name)).lower()
        if key in first:
            yield name, first[key]
        else:
            first[key] = name


def pascal_case(text):
    return "".join(word[0].upper() + word[1:] for word in re.findall(r"[^\W_]+", text))


def new_attributes(items, existing):
    """LinkML attributes from plain descriptions, without the ones that exist."""
    result = {}
    for item in items:
        words = re.findall(r"[^\W_]+", re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", item["name"]))
        key = "_".join(words).lower()
        if key and key not in existing:
            result[key] = {"range": item["range"], "description": item["description"].strip()}
    return result


def add_entries(classes, proposal):
    """Add plain descriptions of classes and relationships. Nothing that exists is changed or removed."""
    known = {name.lower(): name for name in entity_names(classes)}
    added = []
    for item in proposal["classes"]:
        name = pascal_case(item["name"])
        if not name or name in CORE_CLASSES:
            continue
        if name.lower() not in known:
            if name in classes:
                continue  # It belongs to a relationship
            known[name.lower()] = name
            classes[name] = {"is_a": "NamedEntity", "description": item["description"].strip(), "attributes": {}}
            added.append((name, item["parent"]))
        block = classes[known[name.lower()]]
        own = block.get("attributes") or {}
        classes[known[name.lower()]] = {**block, "attributes": {**own, **new_attributes(item["attributes"], own)}}
    for name, parent in added:
        parent = known.get(pascal_case(parent).lower())
        if parent and parent != name and name not in class_ancestors(classes, parent):
            classes[name]["is_a"] = parent

    stated = {link_key(block, classes) for block in classes.values()
              if isinstance(block, dict) and block.get("is_a") == "Triple"}
    for item in proposal["relationships"]:
        subject, obj = [known.get(pascal_case(item[role]).lower()) for role in ("subject", "object")]
        predicate = " ".join(re.findall(r"[^\W_]+(?:[-'][^\W_]+)*", item["predicate"]))
        if not (subject and obj and predicate) or (subject, obj, re.sub(r"[\W_]+", " ", predicate).lower()) in stated:
            continue
        name = subject + pascal_case(predicate) + obj
        if name + "Relationship" in classes or name + "Predicate" in classes:
            continue
        classes[name + "Predicate"] = {"is_a": "RelationshipType", "attributes": {"id": {"equals_string": predicate}}}
        slots = {"subject": {"range": subject}, "object": {"range": obj}, "predicate": {"range": name + "Predicate"}}
        classes[name + "Relationship"] = {
            "is_a": "Triple", "description": item["description"].strip(),
            "slot_usage": {**slots, **new_attributes(item["attributes"], slots)}}


def merge_classes(classes, members, target):
    """Merge classes with the same meaning into one of them, with their attributes and relationships."""
    members = [target, *(name for name in dict.fromkeys(members) if name != target)]
    if len(members) < 2 or any(class_ancestors(classes, name) & set(members) for name in members):
        return  # A class and its superclass are not equivalent
    blocks = [classes[name] or {} for name in members]
    merged = dict(blocks[0])
    merged["attributes"] = {key: value for block in reversed(blocks) for key, value in (block.get("attributes") or {}).items()}
    if sum(bool(definition.get("identifier")) for definition in merged["attributes"].values()) > 1:
        # Keep the identifier of the target, or of the first class that has one.
        keep = next(key for block in blocks for key, value in (block.get("attributes") or {}).items() if value.get("identifier"))
        merged["attributes"] = {key: value if key == keep else {**value, "identifier": False}
                                for key, value in merged["attributes"].items()}
    description = next((block["description"] for block in blocks if block.get("description")), None)
    if description:
        merged["description"] = description
    annotations = {key: value for block in reversed(blocks) for key, value in (block.get("annotations") or {}).items()}
    for key in ("annotators", "prompt.examples"):
        values = [item.strip() for block in blocks for item in str((block.get("annotations") or {}).get(key) or "").split(",")]
        if any(values):
            annotations[key] = ", ".join(dict.fromkeys(filter(None, values)))
    if annotations:
        merged["annotations"] = annotations
    prefixes = list(dict.fromkeys(item for block in blocks for item in block.get("id_prefixes") or []))
    if prefixes:
        merged["id_prefixes"] = prefixes
    if merged.get("abstract"):
        merged["abstract"] = all(block.get("abstract") for block in blocks)
    parents = list(dict.fromkeys(parent for name in members for parent in class_parents(classes, name) if parent != "NamedEntity"))
    if parents:
        merged["is_a"] = parents[0]
        merged["mixins"] = parents[1:]
    classes[target] = merged
    for name in members[1:]:
        del classes[name]
    redirect_references(classes, set(members), target)

    # Both classes may have had the same relationship with a third one.
    stated = set()
    for name, block in list(classes.items()):
        if isinstance(block, dict) and block.get("is_a") == "Triple":
            key = link_key(block, classes)
            if key in stated:
                remove_relationship(classes, name)
            elif key:
                stated.add(key)


def block_ontologies(block):
    """Identifiers of the ontologies that annotate a class. The export writes them in two places."""
    block = block or {}
    annotators = str((block.get("annotations") or {}).get("annotators") or "").split(",")
    ids = [item.strip().split(":")[-1].lower() for item in annotators]
    ids += [str(item).lower() for item in block.get("id_prefixes") or []]
    return [item for item in dict.fromkeys(ids) if item]


def set_block_ontologies(block, ids):
    annotations = {key: value for key, value in (block.get("annotations") or {}).items() if key != "annotators"}
    if ids:
        annotations["annotators"] = ", ".join(f"sqlite:obo:{item}" for item in ids)
    return {**block, "id_prefixes": [item.upper() for item in ids], "annotations": annotations}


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
