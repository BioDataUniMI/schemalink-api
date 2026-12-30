"""The operations of /generate/: what each one needs, asks to the model and does with the reply.

To add one, add an entry to OPERATIONS and, if no existing handler fits, a function to handlers.py.
"""
from dataclasses import dataclass, replace
from typing import Awaitable, Callable, Literal

import yaml

from ontologies import cache as ontology_cache

from . import handlers as h
from .context import changes_context, outline_context, selection_context
from .edit import Edit, GenerationError
from .schema_edits import (CORE_CLASSES, block_ontologies, class_ancestors, entity_names, guideline_targets,
                           shareable_attributes, shared_attribute_groups)

# Collections of examples for the prompt
CLASSES = "only_classes"
RELATIONSHIPS = "classes_and_relationships"
SCHEMAS = "full_schemas"


@dataclass(frozen=True)
class Operation:
    instructions: str
    handler: Callable[[Edit, str], None] | None = None  # None: the reply is the new schema
    collection: str | None = None
    selection: Literal["class", "relationship"] | None = None  # what must be selected
    context: Callable[[Edit], str] | None = selection_context  # what the model reads about the schema
    prepare: Callable[[Edit], Awaitable[None] | None] | None = None  # further checks, additions to the prompt
    response_format: Callable[[Edit], dict] | None = None  # JSON Schema of the reply; None: plain text
    ontologies_first: bool = False  # the model describes only what the ontologies do not define


# Instructions

EXPERT = "You are an expert in LinkML schemas"
BIO_EXPERT = EXPERT + " and biomedical ontologies"
CONTEXT = " Use CONTEXT to improve the output but not include it in the output."
CONTEXT_IN_JSON = " Use CONTEXT to improve the output."

# The selection may have no relationship to imitate, so the format is always stated.
FORMAT = ("Each relationship consists of two classes, both to output when it is new: one with is_a: Triple, whose "
          "slot_usage gives the range of subject, object and predicate, and one with is_a: RelationshipType, whose "
          "attributes.id.equals_string names the relation in plain words. Any other class has is_a: NamedEntity or the name of "
          "its parent. For example, the class Author and the relationship Author writes Book are:\n"
          "classes:\n"
          "  Author:\n"
          "    is_a: NamedEntity\n"
          "    description: A person who writes books.\n"
          "    attributes:\n"
          "      birth_date: {description: When the author was born, range: date}\n"
          "  AuthorWritesBookRelationship:\n"
          "    is_a: Triple\n"
          "    description: An author wrote a book.\n"
          "    slot_usage:\n"
          "      subject: {range: Author}\n"
          "      object: {range: Book}\n"
          "      predicate: {range: AuthorWritesBookPredicate}\n"
          "  AuthorWritesBookPredicate:\n"
          "    is_a: RelationshipType\n"
          "    attributes:\n"
          "      id: {equals_string: writes}\n")

CLASS_FORMAT = ("Any class has is_a: NamedEntity or the name of its parent. For example:\n"
                "classes:\n"
                "  Novelist:\n"
                "    is_a: Author\n"
                "    description: An author who writes novels.\n"
                "    attributes:\n"
                "      debut_date: {description: When the first novel was published, range: date}\n")

YAML = EXPERT + ". Output only valid YAML LinkML, no explanations." + CONTEXT + " " + FORMAT
CLASS_YAML = EXPERT + ". Output only valid YAML LinkML, no explanations." + CONTEXT + " " + CLASS_FORMAT
CARDINALITY = YAML + (" Use nonnegative integer bounds with minimum_cardinality <= maximum_cardinality. "
                      "Equal bounds such as 1..1 are valid.")
DESCRIPTION = EXPERT + ". Output only the description, no explanations." + CONTEXT
LIST = BIO_EXPERT + ". Output only a list whose elements are separated by commas, no explanations." + CONTEXT
CHANGES = EXPERT + ". Output only valid YAML, no explanations. Do not output the whole schema, only its changes. " + FORMAT
GUIDELINES = ("You are an expert in information extraction and annotation guidelines. "
              "Output only the guidelines, as one paragraph of plain text")

NEW_ENTRIES = (" The user's current schema defines the domain. CONTEXT is for syntax only. "
               "Never copy unrelated entities from CONTEXT. Use concrete domain names. "
               "The classes and relationships that the request shows already exist: what you add must differ from all of "
               "them, in name and in meaning. ")
NEW_TRIPLES = NEW_ENTRIES + ("For any new triple provide its subject and object classes, including definitions "
                             "for new entities, and a predicate with attributes.id.equals_string naming the relation.")
NEW_LINKS = NEW_ENTRIES + ("For any new triple provide a predicate with attributes.id.equals_string naming the relation. "
                           "Do not define new entities.")


# Response formats

ATTRIBUTE_TYPES = ["string", "integer", "float", "boolean", "date", "datetime", "uriorcurie"]


def json_format(name, properties):
    return {"type": "json_schema", "json_schema": {"name": name, "schema": {
        "type": "object", "properties": properties, "required": list(properties)}}}


def pairs_format(**fields):
    """A list of objects with these text fields. The values are optional descriptions for the model."""
    properties = {name: {"type": "string", **({"description": text} if text else {})}
                  for name, text in fields.items()}
    result = json_format("pairs_list", {"pairs": {"type": "array", "items": {
        "type": "object", "properties": properties, "required": list(properties)}}})
    return lambda edit: result


DESCRIPTION_PAIRS = pairs_format(class_or_relationship_name=None, description=None)
ONTOLOGY_PAIRS = pairs_format(class_or_relationship_name=None, ontologies=None)
NAME_PAIRS = pairs_format(class_or_predicate_old_name=None, class_or_predicate_new_name=None)
EXAMPLE_PAIRS = pairs_format(
    class_or_relationship_name="Only the class or relationship name, without examples",
    examples="One or more usage examples, must not repeat the class_or_relationship_name")


def guidelines_format(edit):
    # One required key for each target, so that none can be left out.
    return json_format("guidelines", {target: {"type": "string"} for target in edit.targets})


def superclass_format(edit):
    names = {"type": "array", "items": {"type": "string"}}
    return json_format("superclass", {
        "subclasses": names, "attributes": names, "name": {"type": "string"}, "description": {"type": "string"}})


def merge_format(edit):
    # One required key for each class, so that each one is considered. Writing the meaning first avoids wrong pairs.
    def answer(target):
        others = [name for name in edit.targets if name != target]
        fields = {"meaning": {"type": "string"}, "same_as": {"type": "string", "enum": [*others, "none"]}}
        return {"type": "object", "properties": fields, "required": list(fields)}
    return json_format("equivalent_classes", {target: answer(target) for target in edit.targets})


def additions_format(edit):
    def items(properties):
        return {"type": "array", "items": {"type": "object", "properties": properties, "required": list(properties)}}
    text = {"type": "string"}
    attributes = items({"name": text, "range": {"type": "string", "enum": ATTRIBUTE_TYPES}, "description": text})
    return json_format("additions", {
        # Writing it first makes the model consider every question.
        "paths": items({"question": text, "path": text}),
        "classes": items({"name": text, "parent": text, "description": text, "attributes": attributes}),
        "relationships": items({"subject": text, "predicate": text, "object": text, "description": text, "attributes": attributes})})


def specialize_format(edit):
    return json_format("ontologies", {"ontologies": {
        "type": "array", "maxItems": 2, "items": {"type": "string", "enum": list(edit.candidates)}}})


# Preparation

def require_two_classes(edit):
    if len(set(edit.classes) & set(edit.blocks)) < 2:
        raise GenerationError(422, "Select at least two classes.")


def prepare_superclass(edit):
    require_two_classes(edit)
    edit.shareable = shareable_attributes(edit.blocks, edit.classes)
    groups = shared_attribute_groups(edit.shareable)
    if not groups:
        raise GenerationError(422, "The selected classes do not share attributes with the same name and type.")
    taken = [name for name, block in edit.blocks.items()
             if (block or {}).get("is_a") not in CORE_CLASSES - {"NamedEntity"}]
    edit.prompt += "\n\nSHARED ATTRIBUTES (attribute: classes that declare it)\n" + "\n".join(
        f"{key}: {', '.join(names)}" for key, names in groups)
    # Repeated after the schema, where models follow it more reliably.
    edit.prompt += (
        "\n\nThe name is one common word or term for what every subclass is, unless the request gives one. "
        "Never join subclass names or roles with And/Or: for Teacher and Student answer Person, "
        "not TeacherAndStudent. The description says what it is, without mentioning attributes. "
        "Names already taken, choose a different one: " + ", ".join(["NamedEntity", *taken]))


def prepare_merge(edit):
    """Compare the selected classes, or all of them when none is selected."""
    names = entity_names(edit.blocks)
    edit.targets = [name for name in names if name in edit.classes] if edit.classes else names
    if len(edit.targets) < 2:
        raise GenerationError(422, "Select at least two classes." if edit.classes else "The schema needs at least two classes.")
    edit.prompt += (
        "\n\nFor each of these classes write the class that means the same, or none: " + ", ".join(edit.targets)
        + ". Two classes mean the same if they are synonyms (Illness and Disease), an abbreviation and its long form, "
        "spelling variants, or if one adds a generic word (Protein and ProteinEntity). Judge by what their instances "
        "would be: the same concept is often modelled twice with different attributes, relationships and wording of the "
        "description. A more general or more specific class (Drug and Chemical) and a different thing that is only "
        "related (Gene and Protein) do not mean the same.\n"
        "meaning: what one instance of the class is, in a few words. same_as: the class that means the same, or none. "
        "Most classes have none.")


async def prepare_specialization(edit):
    name = edit.classes[0]
    own = block_ontologies(edit.blocks[name])
    ancestors = [item for item in class_ancestors(edit.blocks, name) if item not in CORE_CLASSES]
    used = {item for ancestor in ancestors for item in block_ontologies(edit.blocks[ancestor])}
    edit.inherited = [item for item in own if item in used]
    if not edit.inherited:
        raise GenerationError(422, "This class does not share ontologies with an ancestor.")
    edit.candidates = {item["id"].lower(): item.get("name") or item["id"] for item in await ontology_cache.load()
                       if item["id"].lower() not in used | set(own)}
    if not edit.candidates:
        raise GenerationError(422, "No other ontologies are available.")
    edit.prompt = "\n".join([
        f"Request: {edit.request}",
        f"Class to annotate:\n{yaml.safe_dump({name: edit.blocks[name]}, sort_keys=False)}",
        f"Its ancestors:\n{yaml.safe_dump({item: edit.blocks[item] for item in ancestors}, sort_keys=False)}",
        "Available ontologies (identifier: name):",
        *(f"{key}: {title}" for key, title in edit.candidates.items()),
        f"\nChoose the one or two identifiers whose terms name instances of {name}, and cover it more specifically than "
        f"{', '.join(edit.inherited)}. Ignore ontologies limited to a single species, unless the class is. "
        "Return an empty list if none is suitable."])


def prepare_guidelines(edit):
    edit.targets = guideline_targets(edit.operation, edit.blocks, edit.classes, edit.associations)
    if not edit.targets:
        raise GenerationError(422, "Select a class or a relationship. Abstract classes have no extraction guidelines.")


def prepare_schema_guidelines(edit):
    edit.targets = guideline_targets(edit.operation, edit.blocks, edit.classes, edit.associations)
    if not edit.targets:
        raise GenerationError(422, "Add a class to the schema first.")
    # Repeated after the schema, where models follow it more reliably.
    edit.prompt += (
        "\n\nThe rules apply to any class and relationship, including those added later. Do not name or list "
        "the classes and relationships above, and do not restrict extraction to them. Cover only what they "
        "have in common: generic words, pronouns, abbreviations, repeated mentions, negated, hypothetical or "
        "implicit statements.")


def prepare_schema_name(edit):
    if not entity_names(edit.blocks):
        raise GenerationError(422, "Add a class to the schema first.")
    # As for the description, the model does not see the current name.
    edit.prompt = f"Request: {edit.request}\n\n" + outline_context(replace(edit, schema={**edit.schema, "title": ""}))


def prepare_schema_description(edit):
    if not entity_names(edit.blocks):
        raise GenerationError(422, "Add a class to the schema first.")
    # The current description may be wrong, so the model does not see it.
    edit.prompt = f"Request: {edit.request}\n\n" + outline_context(replace(edit, schema={**edit.schema, "description": ""}))
    # Repeated after the schema, where models follow it more reliably.
    edit.prompt += "\n\nDescribe only what is in the schema above. Never write what it leaves out, does not include or does not focus on."


OPERATIONS = {
    # Whole schema
    "Generate": Operation(
        EXPERT + ". Output only valid YAML LinkML schemas, no explanations." + CONTEXT + " Answer as fast as possible.",
        collection=SCHEMAS, context=None),
    "OpenGPTDialog": Operation(
        CHANGES + "Carry out the request of the user, changing only what it asks for. Output four keys. "
        "classes: every class to change or add, complete with all its attributes, annotations and slots. "
        "rename: old name: new name, for classes to rename. remove: list of the classes to remove. "
        "To rename a relation do not use rename: output its is_a: RelationshipType class with the new equals_string. "
        "schema: title, description, general_entity_annotation_rules or general_relation_annotation_rules of the whole "
        "schema, if the request changes them. Leave a key empty if it does not apply. "
        "Do not copy examples from CONTEXT. If no change is warranted leave all of them empty.",
        h.apply_request, SCHEMAS, context=changes_context),

    "FixInconsistencies": Operation(
        CHANGES + "Correct only the listed problems, with the smallest change that solves each one. Output three keys. "
        "classes: every class to change or add, complete with all its attributes, annotations and slots. "
        "rename: old name: new name, for classes to rename. remove: list of the classes to remove. "
        "To rename a relation do not use rename: output its is_a: RelationshipType class with the new equals_string. "
        "Leave a key empty if it does not apply. Never remove or merge something that no problem mentions.",
        h.fix_problems, context=changes_context),
    "CoverQuestions": Operation(
        EXPERT + " and conceptual modeling. List only what the questions need and the schema does not have yet. "
        "paths: for each question, the classes and relationships that answer it, such as Drug - treats - Disease for a "
        "question about drugs for asthma. Replace each named instance with the class it belongs to. "
        "Then list everything in the paths that the schema does not have. "
        "classes: the new classes, and the existing ones that need new attributes, with only those attributes. "
        "Names are singular and in PascalCase. parent: an existing or new class that is more general, or NamedEntity. "
        "A class is a kind of thing. Never add a class for a single instance named in a question, not even as a child of "
        "another class: for a question about aspirin add Drug, and never Aspirin. "
        "relationships: the new relationships between existing or new classes. The predicate is a verb in plain words, "
        "such as treats or is part of, and it reads from the subject to the object. "
        "An attribute of a relationship is a detail of the link itself, such as its start date. "
        "Reuse the existing classes and relationships whenever they fit. Connect every new class with a relationship. "
        "Do not use attributes for links to things that have a class. Add nothing that the questions do not need.",
        h.add_missing, context=outline_context, response_format=additions_format),
    "MergeEquivalentClasses": Operation(
        EXPERT + " and conceptual modeling. Find the classes that are duplicates of each other.",
        h.merge_equivalent, context=outline_context, prepare=prepare_merge, response_format=merge_format),

    # One class
    "AddClassSimilarToClass": Operation(YAML + NEW_TRIPLES, h.add_similar_classes, SCHEMAS, "class"),
    "AddClassAssociatedToClass": Operation(YAML + NEW_TRIPLES, h.add_associated_class, CLASSES, "class"),
    "AddParentClass": Operation(CLASS_YAML, h.add_parent, SCHEMAS, "class"),
    "AddChildClass": Operation(CLASS_YAML, h.add_child, SCHEMAS, "class"),
    "ReifyClass": Operation(YAML, h.reify, SCHEMAS, "class"),
    "AddAttributesToClass": Operation(CLASS_YAML, h.add_attributes(h.CLASS), SCHEMAS, "class"),
    "AddAttributesDescription": Operation(CLASS_YAML, h.write_attribute_descriptions(h.CLASS, existing=False), SCHEMAS, "class"),
    "AnnotateClassDescription": Operation(
        DESCRIPTION, h.annotate_description(h.CLASS, max_similarity=0.2), CLASSES, "class", ontologies_first=True),
    "AnnotateClassOntology": Operation(LIST, h.add_annotation(h.CLASS, "annotators"), CLASSES, "class"),
    "AnnotateClassExample": Operation(LIST, h.add_annotation(h.CLASS, "prompt.examples"), CLASSES, "class"),
    "FixClassName": Operation(
        EXPERT + ". Output only a name, just one word, no explanations." + CONTEXT, h.rename_class, CLASSES, "class"),
    "FixClassDescription": Operation(DESCRIPTION, h.set_description(h.CLASS), RELATIONSHIPS, "class"),
    "FixClassOntology": Operation(LIST, h.replace_annotation(h.CLASS, "annotators"), SCHEMAS, "class"),
    "SpecializeClassOntology": Operation(
        BIO_EXPERT + ". Choose ontologies for a class among the available ones.",
        h.specialize_ontology, selection="class", context=None, prepare=prepare_specialization, response_format=specialize_format),
    "FixClassExample": Operation(LIST, h.replace_annotation(h.CLASS, "prompt.examples"), SCHEMAS, "class"),
    "FixClassAttributesName": Operation(CLASS_YAML, h.rename_attributes(h.CLASS), RELATIONSHIPS, "class"),
    "FixClassAttributesDescription": Operation(CLASS_YAML, h.write_attribute_descriptions(h.CLASS, existing=True), SCHEMAS, "class"),
    "FixClassAttributesType": Operation(CLASS_YAML, h.retype_attributes(h.CLASS), RELATIONSHIPS, "class"),
    "GenerateClassGuidelines": Operation(
        GUIDELINES + ", no explanations.", h.write_guideline, selection="class", prepare=prepare_guidelines),

    # One relationship
    "AddAttributesToRelationship": Operation(
        YAML, h.add_attributes(h.RELATIONSHIP), RELATIONSHIPS, "relationship"),
    "AddRelationshipAttributesDescription": Operation(
        YAML, h.write_attribute_descriptions(h.RELATIONSHIP, existing=False), SCHEMAS, "relationship"),
    "AnnotateRelationshipDescription": Operation(
        DESCRIPTION, h.annotate_description(h.RELATIONSHIP, max_similarity=0.5), RELATIONSHIPS, "relationship",
        ontologies_first=True),
    "AnnotateRelationshipOntology": Operation(
        LIST, h.add_annotation(h.PREDICATE, "annotators"), RELATIONSHIPS, "relationship"),
    "AnnotateRelationshipExample": Operation(
        LIST, h.add_annotation(h.RELATIONSHIP, "prompt.examples"), RELATIONSHIPS, "relationship"),
    "FixRelationshipName": Operation(
        EXPERT + ". Output only a single word or few words for renaming a predicate, no explanations." + CONTEXT,
        h.rename_relationship, RELATIONSHIPS, "relationship"),
    "FixRelationshipDescription": Operation(
        DESCRIPTION, h.set_description(h.RELATIONSHIP), RELATIONSHIPS, "relationship"),
    "FixRelationshipOntology": Operation(
        LIST, h.replace_annotation(h.PREDICATE, "annotators"), SCHEMAS, "relationship"),
    "FixRelationshipExample": Operation(
        LIST, h.replace_annotation(h.RELATIONSHIP, "prompt.examples"), SCHEMAS, "relationship"),
    "FixRelationshipAttributesName": Operation(
        YAML, h.rename_attributes(h.RELATIONSHIP), SCHEMAS, "relationship"),
    "FixRelationshipAttributesDescription": Operation(
        YAML, h.write_attribute_descriptions(h.RELATIONSHIP, existing=True), SCHEMAS, "relationship"),
    "FixRelationshipAttributesType": Operation(
        YAML, h.retype_attributes(h.RELATIONSHIP), SCHEMAS, "relationship"),
    "FixRelationshipCardinality": Operation(CARDINALITY, h.fix_cardinality, SCHEMAS, "relationship"),
    "GenerateRelationshipGuidelines": Operation(
        GUIDELINES + ", no explanations.", h.write_guideline, selection="relationship", prepare=prepare_guidelines),

    # Several classes and relationships
    # Without examples: the model would copy their classes.
    "AddClassesSimilarToEntities": Operation(CLASS_YAML + NEW_ENTRIES, h.add_similar_classes),
    "AddAssociationsSimilarToEntities": Operation(YAML + NEW_TRIPLES, h.add_similar_associations, RELATIONSHIPS),
    "SuggestRelationships": Operation(
        YAML + NEW_LINKS, h.suggest_relationships, RELATIONSHIPS, prepare=require_two_classes),
    "ExtractSuperclass": Operation(
        EXPERT + " and conceptual modeling. Output only the superclass to extract.", h.apply_superclass,
        prepare=prepare_superclass, response_format=superclass_format),
    "AnnotateSubschemaDescription": Operation(
        BIO_EXPERT + ". Output only a list of updates." + CONTEXT_IN_JSON, h.annotate_descriptions, RELATIONSHIPS,
        response_format=DESCRIPTION_PAIRS, ontologies_first=True),
    "AnnotateSubschemaOntology": Operation(
        BIO_EXPERT + ". Output only a list of ontologies." + CONTEXT_IN_JSON,
        h.add_annotations("ontologies", "annotators"), SCHEMAS, response_format=ONTOLOGY_PAIRS),
    "AnnotateSubschemaExample": Operation(
        BIO_EXPERT + ". Output only lists of examples." + CONTEXT_IN_JSON,
        h.add_annotations("examples", "prompt.examples"), SCHEMAS, response_format=EXAMPLE_PAIRS),
    "FixClassesAndAssociationsName": Operation(
        BIO_EXPERT + ". Output only a list of classes and predicate names." + CONTEXT_IN_JSON,
        h.rename_entries, SCHEMAS, response_format=NAME_PAIRS),
    "FixClassesAndAssociationsDescription": Operation(
        BIO_EXPERT + ". Output only a list of descriptions." + CONTEXT_IN_JSON,
        h.replace_descriptions, SCHEMAS, response_format=DESCRIPTION_PAIRS),
    "FixSubschemaOntology": Operation(
        BIO_EXPERT + ". Output only a list of ontologies." + CONTEXT_IN_JSON,
        h.replace_annotations("ontologies", "annotators"), SCHEMAS, response_format=ONTOLOGY_PAIRS),
    "FixSubschemaExample": Operation(
        BIO_EXPERT + ". Output only lists of examples." + CONTEXT_IN_JSON,
        h.replace_annotations("examples", "prompt.examples"), SCHEMAS, response_format=EXAMPLE_PAIRS),
    "FixSubschemaCardinalities": Operation(CARDINALITY, h.fix_cardinalities, SCHEMAS),
    "GenerateSubschemaGuidelines": Operation(
        GUIDELINES + " for each key.", h.write_guidelines, prepare=prepare_guidelines, response_format=guidelines_format),
    "SuggestSchemaName": Operation(
        EXPERT + ". Output only a name for the whole schema, of two to five words, without quotes or explanations. "
        "Name the subject that the classes have in common, in plain words with spaces, such as Clinical trials of vaccines. "
        "Do not use the words schema, graph, ontology or model.",
        h.set_schema_name, context=None, prepare=prepare_schema_name),
    "AnnotateSchemaDescription": Operation(
        EXPERT + ". Output only the description of the whole schema as plain text, in one or two sentences, without explanations. "
        "Say which domain it covers and which knowledge it represents, so that a reader can tell if it fits their data. "
        "Do not list all the classes, and do not mention YAML or LinkML. "
        "Say only what the schema covers, never what it does not cover, and do not judge it.",
        h.set_schema_description, context=None, prepare=prepare_schema_description),
    "GenerateSchemaGuidelines": Operation(
        GUIDELINES + " for each key.", h.write_guidelines, context=outline_context, prepare=prepare_schema_guidelines,
        response_format=guidelines_format),
}
