"""Suggest how to reorganize a schema: a new superclass for some classes, a relationship that belongs to another class, or a
link between parts that nothing connects.

Asked what to reorganize, the model finds something everywhere and misses what is evident. So the schema itself tells where
something is repeated, and the model only completes statements about it, which a second request confirms."""
import asyncio
import re

from .meaning import INSTRUCTIONS, VALUE_NAMES, YES_NO, ancestors, class_list, problem, words
from .monitor import ask

MAX_CLASSES = 60
MAX_LINKS = 100
MAX_SETS = 12
MAX_PARTS = 6
MAX_PART_CLASSES = 8
BATCH = 20
# Superclasses that say nothing about their subclasses
GENERIC_WORDS = set("entity named thing object item concept element resource class data record type category kind abstract base general "
                    "biological medical biomedical physical information domain term subject agent".split())
NOTHING = "none of them"


def shared_attributes(classes):
    """The attributes that all these classes declare themselves, with the same type."""
    first, *others = [{(item.name, item.range) for item in entry.attributes} for entry in classes]
    return first.intersection(*others)


def traits(entry, links):
    """What a class would share with others of the same kind: attributes that not every class has, and relationships."""
    return {*(("has", item.name, item.range) for item in entry.attributes if not set(words(item.name)[-1:]) & VALUE_NAMES),
            *(("subject", item.predicate, item.object) for item in links if item.subject == entry.name),
            *(("object", item.predicate, item.subject) for item in links if item.object == entry.name)}


def is_generic(name):
    return not set(words(name)) - GENERIC_WORDS


def readable(shared):
    texts = []
    for role, name, other in sorted(shared):
        texts.append(f"the attribute {name}" if role == "has" else f'"{name} {other}"' if role == "subject" else f'"{other} {name}"')
    return " and ".join(texts[:3])


async def check_parents(classes, links, provider):
    """Classes that repeat the same things and are kinds of one concept, which is not in the schema or not their parent."""
    above, by_name = ancestors(classes), {item.name: item for item in classes}
    own = {item.name: traits(item, links) for item in classes}

    def share(a, b):
        return a != b and a not in above[b] and b not in above[a] and own[a] & own[b]
    alike = [name for name in by_name if any(share(name, other) for other in by_name)][:MAX_CLASSES]
    if not alike:
        return []
    key = "the nearest category, narrower than entity, that every {} belongs to, in one or two words".format
    # One by one, the model can choose categories of different levels, such as canine and mammal. The classes that have the same
    # thing are also asked about together, the largest groups first
    sets = {}
    for name in alike:
        for trait in own[name]:
            sets.setdefault(trait, []).append(name)
    sets = sorted({tuple(names) for names in sets.values() if 1 < len(names) <= 8}, key=lambda names: (-len(names), names))[:MAX_SETS]
    asked = [*sets, *((name,) for name in alike)]
    questions = {f"{number}": key(" and every ".join(names)) for number, names in enumerate(asked)}
    # The other classes are not listed, because the model would choose one of them
    reply = await ask(INSTRUCTIONS, class_list([by_name[name] for name in alike]),
                      {number: {text: {"type": "string", "minLength": 1}} for number, text in questions.items()}, provider, fast=False)
    known = {tuple(words(name)): name for name in by_name}

    def existing(group):
        """A class of the schema with this name, or with a shorter one: Area for GeographicArea."""
        parts = words(group)
        return next((known[tuple(parts[start:])] for start in range(len(parts)) if tuple(parts[start:]) in known), None)
    groups = {}
    for number, names in enumerate(asked):
        parts = re.findall(r"[^\W_]+", reply[f"{number}"][questions[f"{number}"]])
        group = "".join(word[0].upper() + word[1:] for word in parts)
        if group and not is_generic(group):
            group = groups.setdefault(existing(group) or group, [])
            group += [name for name in names if name not in group]
    found = []
    for parent, names in groups.items():
        names = [name for name in names if name != parent and parent not in above[name] and name not in above.get(parent, ())]
        names = [name for name in names if any(share(name, other) for other in names)]
        # With a common parent that is specific, another level says little
        if len(names) > 1 and not any(not is_generic(item) for item in set.intersection(*(above[name] for name in names))):
            found.append((parent, names))
    if not found:
        return []

    def statements(parent, name):
        return f"every {name} is a {parent}", f"a {name} can exist that is not a {parent}"
    reply = await ask(INSTRUCTIONS, class_list(classes), {
        parent: {text: YES_NO for name in names for text in statements(parent, name)} for parent, names in found}, provider, fast=False)
    result, used = [], set()
    # The parent of more classes first
    for parent, names in sorted(found, key=lambda item: -len(item[1])):
        names = [name for name in names if name not in used and [reply[parent][text] for text in statements(parent, name)] == ["yes", "no"]]
        names = [name for name in names if any(share(name, other) for other in names)]
        shared = set.intersection(*(own[name] for name in names)) if names else set()
        # Two classes that have only one thing in common are rarely worth a new one
        if len(names) < 2 or (parent not in by_name and len(names) == 2 and len(shared) < 2):
            continue
        used.update(names)
        group = [by_name[name] for name in names]
        if parent in by_name:
            result += [problem(item, "yellow", "missing_parent", f"Every {item.name} is also {'an' if parent[0] in 'AEIOUaeiou' else 'a'} {parent}, but the schema does not say it.",
                               ["FixInconsistencies"], [by_name[parent]]) for item in group]
            continue
        listed = ", ".join(names[:-1]) + f" and {names[-1]}"
        reason = f"{listed} are kinds of {parent}" + (f" and repeat {readable(shared)}" if shared else "") + f". A class {parent} could be their parent."
        # Only the attributes that they share can be moved without rewriting them
        operation = "ExtractSuperclass" if shared_attributes(group) else "FixInconsistencies"
        result.append(problem(group[0], "yellow", "common_parent", reason, [operation], group[1:], [parent]))
    return result


async def check_ends(classes, links, targets, provider):
    """Relationships that are about the instances of another class, or of the parent of the one that has them."""
    names, above = [item.name for item in classes], ancestors(classes)
    by_name = {item.name: item for item in classes}
    stated = {(item.subject, item.predicate, item.object) for item in links}

    def sentence(item, end="", name=""):
        return " ".join((name if end == "subject" else item.subject, item.predicate, name if end == "object" else item.object))
    possible = await ask(
        INSTRUCTIONS + " Each sentence is about one instance of each class.", class_list(classes),
        {f"{number}. {sentence(item)}": {"it can be true": YES_NO} for number, item in enumerate(targets)}, provider, fast=False)
    wrong = [item for number, item in enumerate(targets) if possible[f"{number}. {sentence(item)}"]["it can be true"] == "no"]

    def blanks(item):
        return {"subject": f"___ {item.predicate} a {item.object}", "object": f"a {item.subject} {item.predicate} ___"}
    filled = await ask(
        INSTRUCTIONS + f" Fill each blank with the class that makes the sentence true, or {NOTHING}.", class_list(classes), {
            f"{number}": {blanks(item)[end]: {"type": "string", "enum": [NOTHING, *(name for name in names if name != getattr(item, end))]} for end in blanks(item)}
            for number, item in enumerate(wrong)}, provider, fast=False) if wrong else {}
    found = [(item, end, filled[f"{number}"][text], "wrong") for number, item in enumerate(wrong) for end, text in blanks(item).items()
             if filled[f"{number}"][text] != NOTHING]
    for item in targets:
        ends = {"subject": item.subject, "object": item.object}
        for end, name in ends.items():
            # The same relationship of more subclasses belongs to their parent
            parent = next((parent for parent in by_name[name].parents if parent in by_name), None) if name in by_name else None
            siblings = [other for other in names if parent and parent in above[other]]
            repeated = [other for other in siblings if tuple({**ends, end: other}[key] if key in ends else item.predicate
                                                             for key in ("subject", "predicate", "object")) in stated]
            if parent and len(repeated) > 1 and repeated[0] == name:
                found.append((item, end, parent, "repeated"))
                break
    found = [(item, end, name, why) for item, end, name, why in found
             if (name if end == "subject" else item.subject, item.predicate, name if end == "object" else item.object) not in stated]
    if not found:
        return []
    reply = await ask(INSTRUCTIONS, class_list(classes), {
        f"{number}": {f"it makes sense to say: {sentence(item)}": YES_NO, f"it makes sense to say: {sentence(item, end, name)}": YES_NO,
                      f"a scientific article could state: {sentence(item)}": YES_NO}
        for number, (item, end, name, _) in enumerate(found)}, provider, fast=False)
    result, moved = [], set()
    for number, (item, end, name, why) in enumerate(found):
        now, then, stated_elsewhere = reply[f"{number}"].values()
        if then != "yes" or (why == "wrong" and "yes" in (now, stated_elsewhere)) or item.id in moved:
            continue
        moved.add(item.id)
        old = item.subject if end == "subject" else item.object
        reason = (f"{sentence(item, end, name)} makes more sense than {sentence(item)}." if why == "wrong"
                  else f"More kinds of {name} have it, so it can belong to {name} instead of {old}.")
        # Which end changes, and the class to put there
        result.append(problem(item, "yellow", "misplaced_relationship", reason, ["FixInconsistencies"], values=[end, name]))
    return result


def separate_parts(classes, links):
    """The names of the classes of each part that no relationship or inheritance connects to the others, the largest first."""
    near = {item.name: set() for item in classes}
    for a, b in [*((item.subject, item.object) for item in links), *((item.name, parent) for item in classes for parent in item.parents)]:
        if a in near and b in near:
            near[a].add(b)
            near[b].add(a)
    parts, seen = [], set()
    for name in near:
        if name in seen:
            continue
        part, queue = {name}, [name]
        while queue:
            new = near[queue.pop()] - part
            part |= new
            queue += new
        seen |= part
        parts.append([item for item in near if item in part])
    return sorted(parts, key=len, reverse=True)


async def check_parts(classes, links, provider):
    """Parts of the schema that nothing connects, with two classes that could connect them."""
    by_name = {item.name: item for item in classes}
    parts = separate_parts(classes, links)
    # The largest one is what the others are separate from
    others = parts[1:MAX_PARTS + 1]
    if not others:
        return []

    outside = {name: [other for other in by_name if other not in part] for part in others for name in part[:MAX_PART_CLASSES]}

    def key(name):
        return f"how a {name} can be related to other classes of the list, the most common ways first"
    reply = await ask(
        INSTRUCTIONS + " The schema does not say yet how these classes are related to the others. "
        "sentence: subject, verb and object, whose subject and object are the names of the two classes, in the order that makes it true, "
        "such as Author writes Book. Leave out the classes of unrelated fields: the list can be empty.", class_list(classes),
        {name: {key(name): {"type": "array", "maxItems": 2, "items": {"type": "object", "required": ["class", "sentence"], "properties": {
            "class": {"type": "string", "enum": rest}, "sentence": {"type": "string", "minLength": 1}}}}} for name, rest in outside.items()},
        provider, fast=False)
    pairs = []
    for name in outside:
        for item in reply[name][key(name)]:
            sentence, both = " ".join(item["sentence"].split()).rstrip("."), (name, item["class"])
            named = {other for other in by_name if set(words(other)) and set(words(other)) <= set(words(sentence))}
            # Not through a third class, and not that they are unrelated
            if set(both) <= named and not named - {*both, *(other for end in both for other in named if set(words(other)) < set(words(end)))} \
                    and not {"not", "no", "never", "cannot"} & set(words(sentence)):
                pairs.append((*both, sentence))
    answers = await ask(INSTRUCTIONS, class_list(classes), {
        f"{index}": {f"it can be true: {sentence}": YES_NO} for index, (_, _, sentence) in enumerate(pairs)}, provider, fast=False) if pairs else {}
    result, joined = [], []
    for part in others:
        def is_new(other):
            # The same two parts, seen from the other side
            return not any(part[0] in group and other in group for group in joined)
        good = [pair for index, pair in enumerate(pairs) if pair[0] in part and is_new(pair[1])
                and answers[f"{index}"][f"it can be true: {pair[2]}"] == "yes"]
        listed = ", ".join(part[:4]) + (f" and {len(part) - 4} more" if len(part) > 4 else "")
        separate = f"Nothing connects {listed} to the rest of the schema."
        if good:
            one, other, sentence = good[0]
            joined.append({*part, *next(names for names in parts if other in names)})
            result.append(problem(by_name[one], "yellow", "separate_part", f"{separate} A relationship could do it, such as: {sentence}.",
                                  ["SuggestRelationships"], [by_name[other]]))
        elif len(part) > 1 and not any(part[0] in group for group in joined):
            # The checks that need no model already report a class alone
            result.append(problem(by_name[part[0]], "note", "separate_part", separate, [], [by_name[parts[0][0]]]))
    return result


async def review_structure(request, provider):
    """Suggestions about the targets, or about the whole schema without targets, in the format of the monitor."""
    classes = list({item.name: item for item in reversed(request.classes)}.values())[::-1]
    targets = {*request.class_targets, *request.relationship_targets}
    if len(classes) < 2:
        return []
    links = [item for item in request.relationships if not targets or item.id in request.relationship_targets][:MAX_LINKS]
    checks = [check_parents(classes, request.relationships, provider), check_parts(classes, request.relationships, provider),
              *(check_ends(classes, request.relationships, links[start:start + BATCH], provider) for start in range(0, len(links), BATCH))]
    found = [item for items in await asyncio.gather(*checks) for item in items]
    # A class and a relationship can have the same id
    return [item for item in found if item["kind"] == "relationship" or not targets
            or set(request.class_targets) & {item["id"], *item["related"]}]
