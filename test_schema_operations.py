"""Regression cases for applying model responses, without external services."""
import json
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

import httpx
import yaml

import main
from generation import descriptions, service
from llm_provider import OpenModelError
from ontologies import definitions as ontology_definitions
from routers import generation


class SchemaOperations(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=main.app), base_url="http://test"
        )
        self.addAsyncCleanup(self.client.aclose)
        self.classes = {
            "Author": {"attributes": {"name": {"range": "string"}}},
            "Book": {},
            "AuthorWritesBookPredicate": {"is_a": "RelationshipType"},
            "AuthorWritesBookRelationship": {
                "is_a": "Triple",
                "slot_usage": {
                    "subject": {"range": "Author", "minimum_cardinality": 1, "maximum_cardinality": 3},
                    "object": {"range": "Book"},
                    "predicate": {"range": "AuthorWritesBookPredicate"},
                },
            },
        }
        self.request = {
            "classes_names": [{"caption": "Author"}],
            "associations_names": ["AuthorWritesBook"],
            "full_schema": yaml.safe_dump({"title": "Library", "classes": self.classes}),
            "prompt": "Make the requested change",
        }
        self.model = AsyncMock()
        chroma = AsyncMock()
        chroma.get_collection.return_value.query.return_value = {"ids": [[]]}
        self.chroma = chroma
        for mocked in (
            *(patch.object(module, "complete", self.model) for module in (service, descriptions, generation)),
            patch.object(service, "embed", AsyncMock(return_value=[[1.0]])),
            patch.object(service.chromadb, "AsyncHttpClient", AsyncMock(return_value=chroma)),
        ):
            mocked.start()
            self.addCleanup(mocked.stop)

    async def edit(self, operation, reply, status=200):
        self.model.return_value = reply
        response = await self.client.post("/api/open/generate/", json={**self.request, "operation": operation})
        self.assertEqual(response.status_code, status, response.text)
        if status == 200:
            return yaml.safe_load(response.text)["classes"]

    async def test_free_edit_includes_current_schema(self):
        result = await self.edit("OpenGPTDialog", self.request["full_schema"])
        self.assertEqual(result, self.classes)
        self.assertIn(self.request["full_schema"], self.model.call_args.args[0]["messages"][1]["content"])

    async def test_description_is_plain_text(self):
        result = await self.edit("FixRelationshipDescription", "Writes: authors a book.")
        self.assertEqual(result["AuthorWritesBookRelationship"]["description"], "Writes: authors a book.")

    async def test_subschema_examples_for_classes(self):
        result = await self.edit("AnnotateSubschemaExample",
                                 '{"pairs":[{"class_or_relationship_name":"Author","examples":"Alice"}]}')
        self.assertEqual(result["Author"]["annotations"]["prompt.examples"], "Alice")

    async def test_predicate_ontology(self):
        result = await self.edit("AnnotateSubschemaOntology",
                                 '{"pairs":[{"class_or_relationship_name":"AuthorWritesBookPredicate","ontologies":"sqlite:obo:ro"}]}')
        self.assertEqual(result["AuthorWritesBookPredicate"]["annotations"]["annotators"], "sqlite:obo:ro")

    async def test_indented_fence(self):
        result = await self.edit("AddChildClass", "```yaml\n  Other: {}\n  Novelist:\n    is_a: Author\n```")
        self.assertEqual(result["Novelist"]["is_a"], "Author")

    async def test_invalid_parent_is_an_error(self):
        await self.edit("AddParentClass", "classes: [", 502)

    async def test_missing_description(self):
        result = await self.edit("AddAttributesDescription", "Author:\n  attributes:\n    name:\n      description: Full name")
        self.assertEqual(result["Author"]["attributes"]["name"]["description"], "Full name")

    async def test_name_collision(self):
        self.assertEqual(await self.edit("FixClassName", "Book"), self.classes)

    async def test_unknown_operation(self):
        await self.edit("Unknown", "", 422)
        self.model.assert_not_called()

    async def test_missing_selection(self):
        self.request["classes_names"] = []
        await self.edit("FixClassName", "Writer", 422)
        self.model.assert_not_called()

    async def test_cardinalities(self):
        for op in ("FixRelationshipCardinality", "FixSubschemaCardinalities"):
            for low, high, expected in [(0, 1, (0, 1)), (1, 1, (1, 1)), (4, 2, (1, 3))]:
                with self.subTest(operation=op, low=low, high=high):
                    reply = {"AuthorWritesBookRelationship": {
                        "is_a": "Triple",
                        "slot_usage": {"subject": {"minimum_cardinality": low, "maximum_cardinality": high}},
                    }}
                    result = await self.edit(op, yaml.safe_dump(reply))
                    slots = result["AuthorWritesBookRelationship"]["slot_usage"]
                    self.assertEqual((slots["subject"]["minimum_cardinality"],
                                      slots["subject"]["maximum_cardinality"]), expected)
                    self.assertEqual(slots["object"], {"range": "Book"})

    async def test_complete_new_endpoint_required(self):
        for op in ("AddAssociationsSimilarToEntities", "AddClassAssociatedToClass"):
            for block in (None, {}, {"is_a": "NamedEntity", "description": "A publisher."}):
                with self.subTest(operation=op, block=block):
                    reply = {
                        "WorksForPredicate": {"is_a": "RelationshipType", "attributes": {"id": {"pattern": "works for"}}},
                        "WorksForRelationship": {"is_a": "Triple", "slot_usage": {
                            "subject": {"range": "Author"}, "object": {"range": "Publisher"},
                            "predicate": {"range": "WorksForPredicate"},
                        }},
                    }
                    if block is not None:
                        reply["Publisher"] = block
                    result = await self.edit(op, yaml.safe_dump(reply))
                    self.assertEqual(result, {**self.classes, **reply} if block else self.classes)

    def suggestion(self, subject, obj, name, key):
        return {
            key + "Predicate": {"is_a": "RelationshipType", "attributes": {"id": {"pattern": name}}},
            key + "Relationship": {"is_a": "Triple", "description": "A link.", "slot_usage": {
                "subject": {"range": subject}, "object": {"range": obj},
                "predicate": {"range": key + "Predicate"},
            }},
        }

    async def test_suggested_relationships(self):
        self.classes["Shop"] = {}
        self.request.update(
            full_schema=yaml.safe_dump({"classes": self.classes}),
            classes_names=[{"caption": "Author"}, {"caption": "Book"}],
            associations_names=[],
        )
        valid = self.suggestion("Author", "Book", "reviews", "AuthorReviewsBook")
        reply = {
            **valid,
            **self.suggestion("Author", "Book", "Reviews", "Repeated"),
            **self.suggestion("Author", "Shop", "owns", "OutsideSelection"),
            **self.suggestion("Author", "Publisher", "works for", "NewClass"),
            **self.suggestion("Author", "Author", "knows", "SelfLink"),
            **self.suggestion("Book", "Author", "", "Unnamed"),
            "Publisher": {"is_a": "NamedEntity", "description": "A publisher."},
            "Author": {"description": "Changed"},
        }
        bounded = yaml.safe_load(yaml.safe_dump(valid["AuthorReviewsBookRelationship"]))
        bounded["slot_usage"]["subject"].update(minimum_cardinality=1, maximum_cardinality="unlimited")
        reply["AuthorReviewsBookRelationship"] = bounded
        for blocks in (reply, {"classes": reply}):
            result = await self.edit("SuggestRelationships", yaml.safe_dump(blocks, sort_keys=False))
            self.assertEqual(result, {**self.classes, **valid})

    async def test_suggestion_repeating_existing_relationship(self):
        self.classes["AuthorWritesBookPredicate"]["attributes"] = {"id": {"pattern": "writes"}}
        self.request.update(
            full_schema=yaml.safe_dump({"classes": self.classes}),
            classes_names=[{"caption": "Author"}, {"caption": "Book"}],
        )
        result = await self.edit(
            "SuggestRelationships", yaml.safe_dump(self.suggestion("Author", "Book", "writes", "Again")))
        self.assertEqual(result, self.classes)

    async def test_suggestions_need_two_classes(self):
        for selected in ([], ["Author"], ["Author", "Author"], ["Author", "Missing"]):
            self.request["classes_names"] = [{"caption": name} for name in selected]
            await self.edit("SuggestRelationships", "", 422)
        self.model.assert_not_called()

    async def extract(self, classes, selected, status=200, **choice):
        self.request.update(
            full_schema=yaml.safe_dump({"classes": classes}, sort_keys=False),
            classes_names=[{"caption": name} for name in selected], associations_names=[],
        )
        reply = {"name": "medical person", "description": "A person in a hospital.",
                 "subclasses": selected, "attributes": ["name"], **choice}
        return await self.edit("ExtractSuperclass", json.dumps(reply), status)

    async def test_extract_superclass(self):
        def text(**extra):
            return {"range": "string", "required": False, "identifier": False, **extra}
        classes = {
            "Doctor": {"is_a": "NamedEntity", "attributes": {
                "name": text(description="Full name", required=True), "code": text(), "ward": text()}},
            "Patient": {"is_a": "NamedEntity", "attributes": {
                "name": text(), "code": {**text(), "range": "integer"}, "age": text()}},
            "Room": {"attributes": {"code": text()}},
        }
        result = await self.extract(classes, ["Doctor", "Patient", "Room"],
                                    subclasses=["Doctor", "Patient", "Doctor", "Unknown"], attributes=["name", "code", "age"])
        self.assertEqual(result["MedicalPerson"], {
            "abstract": True, "is_a": "NamedEntity", "description": "A person in a hospital.",
            "attributes": {"name": text(description="Full name")}})
        # The stricter definition stays; code has two types and is not shared.
        self.assertEqual(result["Doctor"], {**classes["Doctor"], "is_a": "MedicalPerson"})
        self.assertEqual(list(result["Patient"]["attributes"]), ["code", "age"])
        self.assertEqual(result["Room"], classes["Room"])
        prompt = self.model.call_args.args[0]["messages"][1]["content"]
        self.assertIn("\nname: Doctor, Patient\ncode: Doctor, Room\n", prompt)
        service.embed.assert_not_called()

    async def test_extract_superclass_in_a_hierarchy(self):
        name = {"attributes": {"name": {"range": "string"}}}
        classes = {
            "Agent": {"attributes": {"id": {"range": "string"}}}, "Asset": {},
            "Doctor": {"is_a": "Agent", **name}, "Surgeon": {"is_a": "Doctor", **name}, "Nurse": {"is_a": "Agent", **name},
            "Robot": {"is_a": "Asset", **name}, "MedicalPerson": {},
        }
        result = await self.extract(classes, ["Doctor", "Surgeon", "Nurse"])
        self.assertEqual(result["BaseMedicalPerson"]["is_a"], "Agent")
        self.assertEqual([result[key]["is_a"] for key in ("Doctor", "Nurse", "Surgeon")],
                         ["BaseMedicalPerson", "BaseMedicalPerson", "Doctor"])
        self.assertEqual(result["Surgeon"], classes["Surgeon"])
        result = await self.extract(classes, ["Doctor", "Robot"])
        self.assertEqual(result["BaseMedicalPerson"]["is_a"], "NamedEntity")
        for key, parent in (("Doctor", "Agent"), ("Robot", "Asset")):
            self.assertEqual(result[key], {"is_a": parent, "attributes": {}, "mixins": ["BaseMedicalPerson"]})

    async def test_extract_superclass_needs_shared_attributes(self):
        name = {"attributes": {"name": {"range": "string"}}}
        classes = {"A": name, "B": {"attributes": {"name": {"range": "integer"}}}, "C": {}, "D": {"is_a": "A", **name}}
        for selected in ([], ["A"], ["A", "A"], ["A", "Missing"], ["A", "B", "C"], ["A", "D"]):
            await self.extract(classes, selected, 422)
        self.model.assert_not_called()
        await self.extract({"A": name, "B": name}, ["A", "B"], 502, subclasses=["A"])
        await self.extract({"A": name, "B": name}, ["A", "B"], 502, name="  ")

    async def test_guidelines_for_one_item(self):
        self.classes["Author"]["annotations"] = {"annotators": "sqlite:obo:x", "annotation_rules": "Old."}
        self.request["full_schema"] = yaml.safe_dump({"classes": self.classes})
        for operation, name in (("GenerateClassGuidelines", "Author"),
                                ("GenerateRelationshipGuidelines", "AuthorWritesBookRelationship")):
            result = await self.edit(operation, '- Extract "names".\n- Ignore: pronouns.')
            block = self.classes[name]
            self.assertEqual(result, {**self.classes, name: {**block, "annotations": {
                **block.get("annotations", {}), "annotation_rules": 'Extract "names". Ignore: pronouns.'}}})
            self.assertNotIn("response_format", self.model.call_args.args[0])
        await self.edit("GenerateClassGuidelines", '""', 502)
        service.embed.assert_not_called()

    async def test_guidelines_for_several_items(self):
        self.classes["Agent"] = {"abstract": True}
        self.request.update(full_schema=yaml.safe_dump({"classes": self.classes}),
                            classes_names=[{"caption": name} for name in ("Author", "Agent", "Book")])
        targets = ["Author", "Book", "AuthorWritesBookRelationship"]
        reply = {name: f"Rules of {name}." for name in targets}
        result = await self.edit("GenerateSubschemaGuidelines", json.dumps({**reply, "Agent": "No."}))
        self.assertEqual({name: block["annotations"]["annotation_rules"]
                          for name, block in result.items() if "annotations" in block}, reply)
        schema = self.model.call_args.args[0]["response_format"]["json_schema"]["schema"]
        self.assertEqual(schema["required"], targets)
        await self.edit("GenerateSubschemaGuidelines", json.dumps({"Author": "Only one."}), 502)

    async def test_guidelines_for_the_schema(self):
        self.model.return_value = json.dumps({"entities": "Ignore pronouns.", "relations": "Be explicit."})
        response = await self.client.post("/api/open/generate/", json={
            **self.request, "operation": "GenerateSchemaGuidelines", "classes_names": [], "associations_names": []})
        self.assertEqual(yaml.safe_load(response.text), {
            "title": "Library", "classes": self.classes,
            "general_entity_annotation_rules": "Ignore pronouns.", "general_relation_annotation_rules": "Be explicit."})
        self.request["full_schema"] = yaml.safe_dump({"classes": {"Author": {}}})
        await self.edit("GenerateSchemaGuidelines", '{"entities": "Ignore pronouns."}')
        schema = self.model.call_args.args[0]["response_format"]["json_schema"]["schema"]
        self.assertEqual(schema["required"], ["entities"])

    async def test_guidelines_need_something_to_extract(self):
        self.request.update(full_schema=yaml.safe_dump({"classes": {"Agent": {"abstract": True}}}),
                            classes_names=[{"caption": "Agent"}], associations_names=[])
        for operation in ("GenerateClassGuidelines", "GenerateRelationshipGuidelines", "GenerateSubschemaGuidelines"):
            await self.edit(operation, "", 422)
        self.request["full_schema"] = yaml.safe_dump({"classes": {}})
        await self.edit("GenerateSchemaGuidelines", "", 422)
        self.model.assert_not_called()

    def ontology_terms(self, *terms):
        """Serve these OLS terms in place of the network."""
        async def get(client, url, **params):
            if url.endswith("/search"):
                self.searches.append(params)
                return {"response": {"docs": [
                    {key: value for key, value in term.items() if key != "obo_definition_citation"}
                    for term in terms if term["ontology_name"] in params["ontology"].split(",") and term["type"] == params["type"]
                    and (params["exact"] == "false" or term["label"] == params["q"])]}}
            return next(term for term in terms if term["short_form"] in url)
        self.searches = []
        mocked = patch.object(ontology_definitions, "_get", get)
        mocked.start()
        self.addCleanup(mocked.stop)

    TERMS = [
        {"iri": "http://x/BO_1", "short_form": "BO_1", "obo_id": "BO:1", "label": "book", "ontology_name": "bo", "type": "class",
         "description": ["Editor note: check.", "A bound text."], "obo_definition_citation": [{"definition": "A bound\n text."}]},
        {"iri": "http://x/BO_2", "short_form": "BO_2", "obo_id": "BO:2", "label": "writer", "ontology_name": "bo", "type": "class",
         "description": ["Who writes."]},
        {"iri": "http://x/RO_1", "short_form": "RO_1", "obo_id": "RO:1", "label": "writes", "ontology_name": "ro", "type": "property",
         "description": ["Creates a text."]},
    ]

    def annotate(self, **annotators):
        for name, value in annotators.items():
            self.classes[name] = {**self.classes[name], "annotations": {"annotators": value}}
        self.classes["AuthorWritesBookPredicate"]["attributes"] = {"id": {"pattern": "writes"}}
        self.request["full_schema"] = yaml.safe_dump({"classes": self.classes})

    async def test_descriptions_from_ontologies(self):
        self.ontology_terms(*self.TERMS)
        self.annotate(Book="sqlite:obo:bo", AuthorWritesBookPredicate="sqlite:obo:ro")
        self.request["classes_names"] = [{"caption": "Book"}]
        for operation, name, text in (
            ("AnnotateClassDescription", "Book", "A bound text. (BO:1)"),
            ("AnnotateRelationshipDescription", "AuthorWritesBookRelationship", "Creates a text. (RO:1)"),
        ):
            result = await self.edit(operation, "Not used")
            self.assertEqual(result, {**self.classes, name: {**self.classes[name], "description": text}})
        self.model.assert_not_called()

    async def test_model_describes_what_ontologies_do_not(self):
        self.ontology_terms(*self.TERMS)
        self.classes["Shop"] = {}
        self.annotate(Book="sqlite:obo:bo", Author="sqlite:obo:bo")
        self.request["classes_names"] = [{"caption": name} for name in ("Author", "Book", "Shop")]
        for chosen, author in (("BO:2", "Who writes. (BO:2)"), ("none", "By the model")):
            self.model.side_effect = [json.dumps({"Author": chosen}), json.dumps({"pairs": [
                {"class_or_relationship_name": name, "description": "By the model"} for name in ("Author", "Book", "Shop")]})]
            result = await self.edit("AnnotateSubschemaDescription", None)
            self.assertEqual([result[name].get("description") for name in ("Author", "Book", "Shop")],
                             [author, "A bound text. (BO:1)", "By the model"])
        select = self.model.call_args_list[0].args[0]["response_format"]["json_schema"]["schema"]
        self.assertEqual(select["properties"], {"Author": {"type": "string", "enum": ["BO:1", "BO:2", "none"]}})

    async def test_descriptions_when_ontologies_are_unreachable(self):
        self.annotate(Author="sqlite:obo:bo")
        with patch.object(ontology_definitions, "_get", AsyncMock(side_effect=httpx.ConnectTimeout("slow"))):
            result = await self.edit("AnnotateClassDescription", "By the model")
        self.assertEqual(result["Author"]["description"], "By the model")

    async def test_descriptions_without_ontologies(self):
        self.ontology_terms(*self.TERMS)
        self.annotate(Author="sqlite:obo:drugbank, sqlite:obo:rnacentral")
        result = await self.edit("AnnotateClassDescription", "By the model")
        self.assertEqual(result["Author"]["description"], "By the model")
        self.assertEqual(self.searches, [])

    async def test_entity_names_as_words(self):
        for name, words in (("BiologicalProcess", "biological process"), ("RNAMolecule", "rna molecule"),
                            ("biological_process", "biological process"), ("is treated by", "is treated by")):
            self.assertEqual(ontology_definitions.to_words(name), words)

    async def test_generated_examples(self):
        result = await self.edit("Generate", 'classes:\n  Author:\n    annotations:\n      prompt.examples: "Alice", "Bob"')
        self.assertEqual(result["Author"]["annotations"]["prompt.examples"], "Alice, Bob")

    async def test_explanation_does_not_call_embeddings(self):
        for op in ("ExplainClass", "ExplainRelationship", "ExplainEntities"):
            self.model.return_value = "An explanation"
            response = await self.client.post("/api/open/ask/", json={"operation": op, "prompt": "Explain"})
            self.assertEqual(response.text, "An explanation")
        service.embed.assert_not_called()

    async def test_renaming_preserves_references(self):
        self.classes["Writer"] = {"is_a": "Author"}
        self.request["full_schema"] = yaml.safe_dump({"classes": self.classes})
        result = await self.edit("FixClassName", "Person")
        self.assertEqual(result["Writer"]["is_a"], "Person")
        self.assertEqual(result["AuthorWritesBookRelationship"]["slot_usage"]["subject"]["range"], "Person")

    async def test_pubmed_keywords(self):
        body = {"entities": [{"name": "miRNA", "description": "Small RNA"}, {"name": "Disease"}],
                "relations": [{"subject": "miRNA", "predicate": "over expressed in", "object": "Disease"}],
                "exclude": ["cancer"]}
        self.model.return_value = '{"keywords": ["microRNA", " gene  expression ", "disease"]}'
        response = await self.client.post("/api/open/pubmed-keywords/", json=body)
        self.assertEqual(response.json(), {"keywords": ["microRNA", "gene expression", "disease"]})
        self.assertEqual(self.model.call_args.kwargs, {"provider": "open"})
        prompt = self.model.call_args.args[0]["messages"][1]["content"]
        for expected in ("miRNA: Small RNA", "miRNA - over expressed in - Disease", "cancer"):
            self.assertIn(expected, prompt)

        for reply in ('{"keywords": ["miRNA", "mirna", "disease"]}', "not json", '{"keywords": null}'):
            self.model.return_value = reply
            response = await self.client.post("/api/open/pubmed-keywords/", json=body)
            self.assertEqual(response.status_code, 502, reply)

        self.assertEqual((await self.client.post("/api/open/pubmed-keywords/", json={"entities": []})).status_code, 422)

    async def test_retrieval_uses_the_provider_of_the_request(self):
        self.chroma.get_collection.return_value.query.return_value = {
            "ids": [["a"]], "metadatas": [[{"content": "EXAMPLE SCHEMA"}]]}
        self.model.return_value = self.request["full_schema"]
        for provider, collection in (("open", "full_schemas-qwen3-embedding-0.6b"),
                                          ("openai", "full_schemas-text-embedding-3-small")):
            response = await self.client.post(f"/api/{provider}/generate/", json={**self.request, "operation": "Generate"})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(service.embed.call_args.kwargs, {"provider": provider, "query": True})
            self.assertEqual(self.model.call_args.kwargs, {"provider": provider})
            self.chroma.get_collection.assert_called_with(collection)
            self.assertIn("EXAMPLE SCHEMA", self.model.call_args.args[0]["messages"][1]["content"])

        service.embed.side_effect = OpenModelError("Embedding model unavailable.")
        await self.edit("Generate", "", 502)
