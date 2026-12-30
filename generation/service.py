"""Steps of /generate/: read the request, retrieve examples, ask the model, apply its reply."""
import inspect
import json
import logging
import re
from copy import deepcopy
from textwrap import dedent

import chromadb
import yaml

from llm_provider import collection_for, complete, embed

from .context import selection_context
from .descriptions import describe_from_ontologies
from .edit import Edit, GenerationError
from .operations import OPERATIONS
from .schema_edits import repair_changes, update_predicates

MAX_EXAMPLES = 3
MAX_EXAMPLE = 6000  # characters


async def generate(body, provider):
    """Return the updated schema as YAML text."""
    edit = read_request(body)
    operation = OPERATIONS[edit.operation]
    if edit.operation != "Generate":
        read_schema(edit)
        check_selection(edit, operation)
    edit.prompt = f"Request: {edit.request}\n\n{operation.context(edit)}" if operation.context else edit.request
    if operation.prepare:
        pending = operation.prepare(edit)
        if inspect.isawaitable(pending):
            await pending
    if operation.ontologies_first and await fill_from_ontologies(edit, provider):
        return dump(edit.schema)
    if operation.collection:
        await add_examples(edit, operation.collection, provider)

    params = {
        "model": "gpt-4o-mini",
        "temperature": 0,
        "messages": [
            {"role": "system", "content": operation.instructions},
            {"role": "user", "content": edit.prompt},
        ],
    }
    if operation.response_format:
        params["response_format"] = operation.response_format(edit)
    reply = clean_reply(await complete(params, provider=provider))

    if operation.handler is None:
        schema = check_schema(reply)
        return dump(schema) if update_predicates(schema["classes"], {}) else reply
    original = deepcopy(edit.blocks)
    try:
        operation.handler(edit, reply)
        update_predicates(edit.blocks, original)
        repair_changes(edit.blocks, original)
        return dump(edit.schema)
    except (yaml.YAMLError, ValueError, TypeError, KeyError, AttributeError, IndexError) as error:
        raise GenerationError(
            502, "The model response could not be applied. Your schema has been preserved.") from error


def dump(schema):
    return yaml.dump(schema, sort_keys=False)


def read_request(body):
    prompt = body.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise GenerationError(422, "Enter a request before running the operation.")
    classes, associations = body.get("classes_names") or [], body.get("associations_names") or []
    if (not isinstance(classes, list) or not isinstance(associations, list)
            or not all(isinstance(item, dict) and isinstance(item.get("caption"), str) for item in classes)
            or not all(isinstance(name, str) for name in associations)):
        raise GenerationError(422, "Invalid schema selection.")
    operation = body.get("operation")
    if operation is None:
        operation = "Generate"
    if not isinstance(operation, str) or operation not in OPERATIONS:
        raise GenerationError(422, "Unknown schema operation.")
    schema = body.get("full_schema")
    if isinstance(schema, str) and schema.strip():
        # Pages opened before this change still write the whole schema in the prompt.
        prompt = prompt.replace(schema, "").strip() or prompt
    return Edit(operation, prompt, schema, [item["caption"] for item in classes], associations)


def read_schema(edit):
    try:
        schema = yaml.safe_load(edit.schema_text) if isinstance(edit.schema_text, str) else None
    except yaml.YAMLError:
        schema = None
    if not isinstance(schema, dict) or not isinstance(schema.get("classes"), dict):
        raise GenerationError(422, "Select a valid LinkML schema.")
    update_predicates(schema["classes"], schema["classes"])
    edit.schema = schema


def check_selection(edit, operation):
    if operation.selection == "relationship" and (
            not edit.associations or edit.relationships[0] not in edit.blocks):
        raise GenerationError(422, "Select a relationship.")
    if operation.selection == "class" and (not edit.classes or edit.classes[0] not in edit.blocks):
        raise GenerationError(422, "Select a class.")


def explanation_prompt(body):
    """A question about the selection, with what it involves. Without a schema, the prompt stays as it is."""
    if not body.get("full_schema"):
        return body["prompt"]
    edit = read_request({**body, "operation": "OpenGPTDialog"})
    read_schema(edit)
    return f"{edit.request}\n\n{selection_context(edit)}"


async def fill_from_ontologies(edit, provider):
    """Describe the selected entries that an ontology defines, and leave the others to the model.

    Return True if none is left."""
    names = {
        "class": edit.classes[:1], "relationship": edit.relationships[:1], None: edit.classes + edit.relationships,
    }[OPERATIONS[edit.operation].selection]
    targets = [name for name in names if name in edit.blocks]
    described = await describe_from_ontologies(edit.blocks, targets, provider)
    if not described:
        return False
    for name, description in described.items():
        edit.blocks[name] = {**edit.blocks[name], "description": description}
    remaining = [name for name in targets if name not in described]
    edit.classes = [name for name in edit.classes if name not in described]
    edit.associations = [name for name in edit.associations if name + "Relationship" not in described]
    edit.prompt += f"\n\nDescribe only: {', '.join(remaining)}. The others are already done."
    return not remaining


def example_query(edit):
    """What examples to look for. The first line of a request says what to do, and the others are details of the reply."""
    if edit.operation in ("Generate", "OpenGPTDialog"):
        return edit.request
    names = [name for name in edit.classes + edit.relationships if name in edit.blocks][:10]
    return "\n".join([edit.request.strip().split("\n")[0],
                      *(f"{name}: {(edit.blocks[name] or {}).get('description') or ''}" for name in names)])


async def add_examples(edit, collection_name, provider):
    # The question is embedded by the same provider that answers it.
    [query_embedding] = await embed([example_query(edit)], provider=provider, query=True)
    name = collection_for(collection_name, provider=provider)
    try:
        client = await chromadb.AsyncHttpClient(host="localhost", port=8001)
        collection = await client.get_collection(name)
        results = await collection.query(query_embeddings=[query_embedding], n_results=10, include=["metadatas"])
    except Exception as error:
        logging.error("Collection %s not available, run build_embeddings.py: %r", name, error)
        raise GenerationError(500, "Error retrieving the example schemas.") from error
    if results["ids"][0]:
        examples = [meta["content"] for meta in results["metadatas"][0]]
        if edit.operation != "Generate":
            # They show how such entries are written: a few are enough, preferably short.
            examples = sorted(examples, key=lambda text: len(text) > MAX_EXAMPLE)[:MAX_EXAMPLES]
        edit.prompt += "\nCONTEXT:\n" + "".join(f"\n{text}\n\n" for text in examples)


def clean_reply(reply):
    """Remove the Markdown fence, and repair two mistakes that models make in YAML."""
    if not isinstance(reply, str) or not reply.strip():
        raise GenerationError(502, "The model returned an empty response.")
    reply = re.sub(r"^\s*```(?:ya?ml|json)?[ \t]*\r?\n", "", reply, flags=re.I)
    reply = re.sub(r"\n[ \t]*```\s*$", "", reply)
    # Dedent the complete block before stripping the first line. Otherwise
    # subsequent classes in an indented Markdown fence become invalid YAML.
    reply = dedent(reply.split("\nCONTEXT")[0]).strip()

    # Some responses quote each example separately, which is invalid YAML.
    # Only repair that specific scalar, leaving block text and JSON intact.
    def join_examples(match):
        values = json.loads("[" + match.group(2) + "]")
        return match.group(1) + json.dumps(", ".join(values), ensure_ascii=False)

    reply = re.sub(
        r'(?m)^([ \t]*prompt\.examples:[ \t]*)("[^"\\\n]*"(?:[ \t]*,[ \t]*"[^"\\\n]*")+)[ \t]*$',
        join_examples, reply)
    return re.sub(r"(?m)^([ \t]*)mixins: \{\}$", r"\1mixins: []", reply)


def check_schema(reply):
    try:
        schema = yaml.safe_load(reply)
    except yaml.YAMLError:
        schema = None
    if not isinstance(schema, dict) or not isinstance(schema.get("classes"), dict):
        raise GenerationError(502, "The model returned an invalid schema.")
    return schema
