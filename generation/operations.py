"""The operations of /generate/: what each one needs, asks to the model and does with the reply.

To add one, add an entry to OPERATIONS and, if no existing handler fits, a function to handlers.py.
"""
from dataclasses import dataclass
from typing import Callable, Literal

from . import handlers as h
from .edit import Edit, GenerationError
from .schema_edits import CORE_CLASSES, guideline_targets, shareable_attributes, shared_attribute_groups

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
    prepare: Callable[[Edit], None] | None = None  # further checks, additions to the prompt
    response_format: Callable[[Edit], dict] | None = None  # JSON Schema of the reply; None: plain text
    ontologies_first: bool = False  # the model describes only what the ontologies do not define


# Instructions

EXPERT = "You are an expert in LinkML schemas"
BIO_EXPERT = EXPERT + " and biomedical ontologies"
CONTEXT = " Use CONTEXT to improve the output but not include it in the output."
CONTEXT_IN_JSON = " Use CONTEXT to improve the output."

YAML = EXPERT + ". Output only valid YAML LinkML, no explanations." + CONTEXT
CARDINALITY = YAML + (" Use nonnegative integer bounds with minimum_cardinality <= maximum_cardinality. "
                      "Equal bounds such as 1..1 are valid.")
DESCRIPTION = EXPERT + ". Output only the description, no explanations." + CONTEXT
LIST = BIO_EXPERT + ". Output only a list whose elements are separated by commas, no explanations." + CONTEXT
GUIDELINES = ("You are an expert in information extraction and annotation guidelines. "
              "Output only the guidelines, as one paragraph of plain text")

NEW_ENTRIES = (" The user's current schema defines the domain. CONTEXT is for syntax only. "
               "Never copy unrelated entities from CONTEXT. Use concrete domain names. ")
NEW_TRIPLES = NEW_ENTRIES + ("For any new triple provide its subject and object classes, including definitions "
                             "for new entities, and a predicate with attributes.id.pattern naming the relation.")
NEW_LINKS = NEW_ENTRIES + ("For any new triple provide a predicate with attributes.id.pattern naming the relation. "
                           "Do not define new entities.")


# Response formats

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


def include_schema(edit):
    edit.prompt = f"Request: {edit.prompt}\nCurrent schema:\n{edit.schema_text}"


OPERATIONS = {
    # Whole schema
    "Generate": Operation(
        EXPERT + ". Output only valid YAML LinkML schemas, no explanations." + CONTEXT + " Answer as fast as possible.",
        collection=SCHEMAS),
    "OpenGPTDialog": Operation(
        "Edit the supplied LinkML schema according to the user's request. "
        "Return the entire updated YAML schema, including the unchanged classes, "
        "relationships, annotations and metadata. Do not copy examples from CONTEXT. "
        "If no change is warranted return the original schema. Return YAML only.",
        collection=SCHEMAS, prepare=include_schema),

    # One class
    "AddClassSimilarToClass": Operation(YAML + NEW_TRIPLES, h.add_similar_classes, SCHEMAS, "class"),
    "AddClassAssociatedToClass": Operation(YAML + NEW_TRIPLES, h.add_associated_class, CLASSES, "class"),
    "AddParentClass": Operation(YAML, h.add_parent, SCHEMAS, "class"),
    "AddChildClass": Operation(YAML, h.add_child, SCHEMAS, "class"),
    "ReifyClass": Operation(YAML, h.reify, SCHEMAS, "class"),
    "AddAttributesToClass": Operation(YAML, h.add_attributes(h.CLASS), SCHEMAS, "class"),
    "AddAttributesDescription": Operation(YAML, h.describe_attributes(h.CLASS), SCHEMAS, "class"),
    "AnnotateClassDescription": Operation(
        DESCRIPTION, h.annotate_description(h.CLASS, max_similarity=0.2), CLASSES, "class", ontologies_first=True),
    "AnnotateClassOntology": Operation(LIST, h.add_annotation(h.CLASS, "annotators"), CLASSES, "class"),
    "AnnotateClassExample": Operation(LIST, h.add_annotation(h.CLASS, "prompt.examples"), CLASSES, "class"),
    "FixClassName": Operation(
        EXPERT + ". Output only a name, just one word, no explanations." + CONTEXT, h.rename_class, CLASSES, "class"),
    "FixClassDescription": Operation(DESCRIPTION, h.set_description(h.CLASS), RELATIONSHIPS, "class"),
    "FixClassOntology": Operation(LIST, h.replace_annotation(h.CLASS, "annotators"), SCHEMAS, "class"),
    "FixClassExample": Operation(LIST, h.replace_annotation(h.CLASS, "prompt.examples"), SCHEMAS, "class"),
    "FixClassAttributesName": Operation(YAML, h.rename_attributes(h.CLASS), RELATIONSHIPS, "class"),
    "FixClassAttributesDescription": Operation(YAML, h.rewrite_attribute_descriptions, SCHEMAS, "class"),
    "FixClassAttributesType": Operation(YAML, h.retype_attributes(h.CLASS), RELATIONSHIPS, "class"),
    "GenerateClassGuidelines": Operation(
        GUIDELINES + ", no explanations.", h.write_guideline, selection="class", prepare=prepare_guidelines),

    # One relationship
    "AddAttributesToRelationship": Operation(
        YAML, h.add_attributes(h.RELATIONSHIP), RELATIONSHIPS, "relationship"),
    "AddRelationshipAttributesDescription": Operation(
        YAML, h.describe_attributes(h.RELATIONSHIP), SCHEMAS, "relationship"),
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
    "FixRelationshipAttributesType": Operation(
        YAML, h.retype_attributes(h.RELATIONSHIP), SCHEMAS, "relationship"),
    "FixRelationshipCardinality": Operation(CARDINALITY, h.fix_cardinality, SCHEMAS, "relationship"),
    "GenerateRelationshipGuidelines": Operation(
        GUIDELINES + ", no explanations.", h.write_guideline, selection="relationship", prepare=prepare_guidelines),

    # Several classes and relationships
    "AddClassesSimilarToEntities": Operation(YAML, h.add_similar_classes, RELATIONSHIPS),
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
    "GenerateSchemaGuidelines": Operation(
        GUIDELINES + " for each key.", h.write_guidelines, prepare=prepare_schema_guidelines,
        response_format=guidelines_format),
}
