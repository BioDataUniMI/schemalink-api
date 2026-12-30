"""Regression cases for applying model responses, without external services."""
import json
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import yaml

import main
from dependencies import get_db
from generation import descriptions, meaning, monitor, questions, review, service
from generation.operations import OPERATIONS
from llm_provider import OpenModelError
import server_load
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
            *(patch.object(module, "complete", self.model) for module in (service, descriptions, monitor, questions, review, generation)),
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
        self.assertIn("range: AuthorWritesBookPredicate", self.sent())
        result = await self.edit("OpenGPTDialog", yaml.safe_dump({
            "schema": {"description": "Books.", "license": "none"}, "rename": {"Book": "Volume"},
            "classes": {"Reader": {"is_a": "NamedEntity", "description": "Who reads."}}}))
        self.assertEqual(set(result) - set(self.classes), {"Volume", "Reader"})
        self.assertEqual(result["Author"], self.classes["Author"])
        await self.edit("OpenGPTDialog", "I cannot do it", 502)

    def sent(self):
        return self.model.call_args.args[0]["messages"][1]["content"]

    def large_schema(self):
        self.schema(Novel={"is_a": "Book", "description": "A long story."}, Printer={"description": "Prints."},
                    **{f"Other{i}": {"description": "x" * 150, "attributes": {f"field{i}": {"range": "string", "description": "y" * 300}}}
                       for i in range(100)})

    async def test_context_is_what_the_selection_involves(self):
        self.large_schema()
        self.request["prompt"] = "Improve it.\n\n" + self.request["full_schema"]  # as older pages do
        await self.edit("FixClassDescription", "Who writes.")
        prompt = self.sent()
        self.assertLess(len(prompt), 3000)
        self.assertEqual(prompt.count("Improve it."), 1)
        for text in ("  Author:\n    attributes:", "  AuthorWritesBookRelationship:", "\n- Novel, a kind of Book: A long story.",
                     "classes of the schema: Other0, "):
            self.assertIn(text, prompt)
        self.assertNotIn("field1", prompt)

    async def test_context_always_fits(self):
        self.large_schema()
        self.request["classes_names"] = [{"caption": f"Other{i}"} for i in range(100)]
        await self.edit("AnnotateSubschemaExample", json.dumps({"pairs": []}))
        self.assertIn("Also involved:\n- Other", self.sent())
        self.assertIn("[field99 (string)]", self.sent())
        for operation, reply in (("GenerateSchemaGuidelines", '{"entities": "a", "relations": "b"}'), ("OpenGPTDialog", "classes: {}")):
            await self.edit(operation, reply)
            self.assertLess(len(self.sent()), 65_000)

    async def test_free_edit_of_a_large_schema_keeps_what_the_model_did_not_see(self):
        self.large_schema()
        self.request.update(prompt="Add a pen name to the author, and a price to all the others", classes_names=[], associations_names=[])
        reply = {"classes": {"Author": {"attributes": {"pen_name": {"range": "string"}}},
                             "Other1": {"attributes": {"price": {"range": "float"}}}}}
        result = await self.edit("OpenGPTDialog", yaml.safe_dump(reply))
        self.assertIn("  Author:\n    attributes:", self.sent())
        # The model has seen the whole Author, so it has removed its name.
        self.assertEqual(list(result["Author"]["attributes"]), ["pen_name"])
        self.assertEqual(list(result["Other1"]["attributes"]), ["field1", "price"])
        self.assertEqual(result["Other1"]["description"], "x" * 150)

    async def test_few_examples_found_from_the_request(self):
        self.chroma.get_collection.return_value.query.return_value = {
            "ids": [["1", "2", "3", "4", "5"]], "metadatas": [[{"content": text} for text in ("L" * 9000, "one", "two", "three", "four")]]}
        self.request["prompt"] = "Describe Author.\nReturn only the description."
        await self.edit("FixClassDescription", "Who writes.")
        self.assertEqual(service.embed.call_args.args[0], ["Describe Author.\nAuthor: \nAuthorWritesBookRelationship: "])
        self.assertTrue(self.sent().endswith("CONTEXT:\n\none\n\n\ntwo\n\n\nthree\n\n"))

    async def test_parent_can_be_an_existing_class(self):
        self.schema(Person={"description": "A human."}, Novelist={"is_a": "Author"})
        reply = lambda parent: yaml.safe_dump({"classes": {"Author": {"is_a": parent}}})
        self.assertEqual((await self.edit("AddParentClass", reply("Person")))["Author"]["is_a"], "Person")
        for parent in ("Novelist", "Author", "Missing", "NamedEntity", "AuthorWritesBookPredicate"):
            self.assertNotIn("is_a", (await self.edit("AddParentClass", reply(parent)))["Author"])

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

    async def test_attribute_descriptions_are_added_or_corrected(self):
        relationship = "AuthorWritesBookRelationship"
        attributes = {"year": {"range": "integer", "description": "Old."}, "place": {"range": "string"}}
        self.classes["Author"]["attributes"] = dict(attributes)
        self.classes[relationship]["slot_usage"].update(attributes)
        self.request["full_schema"] = yaml.safe_dump({"title": "Library", "classes": self.classes})
        proposed = {name: {"range": "boolean", "description": "New."} for name in ("year", "place", "invented", "subject")}
        for operation, target, section, changed in (
                ("AddAttributesDescription", "Author", "attributes", "place"),
                ("FixClassAttributesDescription", "Author", "attributes", "year"),
                ("AddRelationshipAttributesDescription", relationship, "slot_usage", "place"),
                ("FixRelationshipAttributesDescription", relationship, "slot_usage", "year")):
            with self.subTest(operation):
                result = await self.edit(operation, yaml.safe_dump({target: {"description": "Other.", section: proposed}}))
                expected = {**self.classes[target], section: {
                    **self.classes[target][section], changed: {**attributes[changed], "description": "New."}}}
                self.assertEqual(result, {**self.classes, target: expected})

    async def test_names_of_relations_and_identifiers_of_their_terms(self):
        predicate, relationship = "AuthorWritesBookPredicate", "AuthorWritesBookRelationship"

        def identifier(result):
            return result[predicate]["attributes"]["id"]

        def named(**values):
            self.classes[predicate]["attributes"] = {"id": values}
            self.schema()
        # Older schemas have the name in the pattern
        named(pattern="writes")
        result = await self.edit("FixRelationshipDescription", "Who wrote what.")
        self.assertEqual(identifier(result), {"equals_string": "writes"})
        self.assertIn("equals_string: writes", self.sent())
        named(pattern="RO:0000001", equals_string="writes")
        result = await self.edit("FixRelationshipDescription", "Who wrote what.")
        self.assertEqual(identifier(result), {"pattern": "RO:0000001", "equals_string": "writes"})
        self.assertIn("equals_string: writes", self.sent())
        # A new name needs another term
        self.assertEqual(identifier(await self.edit("FixRelationshipName", "authored")), {"equals_string": "authored"})
        for new, expected in (({"equals_string": "authored"}, "authored"), ({"pattern": "authored"}, "authored"),
                              ({"pattern": "RO:0000001", "equals_string": "authored"}, "authored")):
            reply = {"classes": {predicate: {"is_a": "RelationshipType", "attributes": {"id": new}}}}
            self.assertEqual(identifier(await self.edit("FixInconsistencies", yaml.safe_dump(reply))), {"equals_string": expected})
        # Models invent identifiers
        invented = {"pattern": "RO:1234567", "equals_string": "writes"}
        reply = {"classes": {**self.classes, predicate: {"is_a": "RelationshipType", "attributes": {"id": invented}}}}
        for operation in ("Generate", "FixInconsistencies"):
            self.assertEqual(identifier(await self.edit(operation, yaml.safe_dump(reply))), {"equals_string": "writes"})
        self.assertIn(relationship, result)

    async def test_term_ids(self):
        def term(label, identifier, **more):
            return {"iri": "http://purl.obolibrary.org/obo/" + identifier, "short_form": identifier, "label": label, "ontology_name": "ro", **more}
        asked = []

        async def get(client, url, **params):
            asked.append((params["q"], params["ontology"], params["type"]))
            if params["q"] == "breaks":
                raise httpx.ConnectError("Down")
            return {"response": {"docs": [term("causes condition", "RO_0003303"), term("part of", "BFO_0000050", exact_synonyms=["part_of"]),
                                          term("odd", "http://x.org/odd")]}}
        with patch.object(ontology_definitions, "_get", get):
            response = await self.client.post("/api/ontologies/term_ids", json={"relations": [
                {"name": name, "ontologies": ontologies} for name, ontologies in (
                    ("causes condition", ["RO"]), ("Causes_Condition", ["ro"]), ("part of", ["ro"]), ("causes", ["ro"]),
                    ("causes condition", []), ("breaks", ["ro"]), ("odd", ["ro"]), ("", ["ro"]))]})
        self.assertEqual(response.json(), ["RO:0003303", "RO:0003303", "BFO:0000050", None, None, None, None, None])
        self.assertEqual(len(asked), 5)
        self.assertEqual(asked[0], ("causes condition", "ro", "property"))
        response = await self.client.post("/api/ontologies/term_ids", json={"relations": [{"name": "x" * 201, "ontologies": []}]})
        self.assertEqual(response.status_code, 422)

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
                        "WorksForPredicate": {"is_a": "RelationshipType", "attributes": {"id": {"equals_string": "works for"}}},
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
            key + "Predicate": {"is_a": "RelationshipType", "attributes": {"id": {"equals_string": name}}},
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
        self.classes["AuthorWritesBookPredicate"]["attributes"] = {"id": {"equals_string": "writes"}}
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
        self.classes["AuthorWritesBookPredicate"]["attributes"] = {"id": {"equals_string": "writes"}}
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
            self.assertEqual(self.model.call_args.args[0]["messages"], [{"role": "user", "content": "Explain"}])
        self.large_schema()
        await self.client.post("/api/open/ask/", json={**self.request, "operation": "ExplainClass", "prompt": "Explain"})
        prompt = self.model.call_args.args[0]["messages"][0]["content"]
        self.assertTrue(prompt.startswith("Explain\n\nWhat the request is about:"))
        self.assertLess(len(prompt), 3000)
        response = await self.client.post("/api/open/ask/", content="Plain text")
        self.assertEqual(self.model.call_args.args[0]["messages"][0]["content"], "Plain text")
        service.embed.assert_not_called()

    async def test_renaming_preserves_references(self):
        self.classes["Writer"] = {"is_a": "Author"}
        self.request["full_schema"] = yaml.safe_dump({"classes": self.classes})
        result = await self.edit("FixClassName", "Person")
        self.assertEqual(result["Writer"]["is_a"], "Person")
        self.assertEqual(result["AuthorWritesBookRelationship"]["slot_usage"]["subject"]["range"], "Person")

    def schema(self, **classes):
        self.request["full_schema"] = yaml.safe_dump({"classes": {**self.classes, **classes}})

    async def test_fix_applies_only_the_listed_changes(self):
        self.classes["Author"]["annotations"] = {"annotators": "sqlite:obo:bo"}
        self.schema(Draft={"is_a": "Book"}, Sketch={"is_a": "Draft", "attributes": {"of": {"range": "Draft"}}})
        result = await self.edit("FixInconsistencies", yaml.safe_dump({
            "rename": {"Book": "Volume"},
            "remove": ["Draft", "Unknown", "Triple"],
            "classes": {"Author": {"description": "A writer."}, "Orphan": {"is_a": "Nowhere"},
                        "BadRelationship": {"is_a": "Triple", "slot_usage": {"subject": {"range": "Author"}}}}}))
        self.assertEqual(result["Author"], {**self.classes["Author"], "description": "A writer."})
        self.assertEqual(result["Sketch"], {"is_a": "Volume", "attributes": {"of": {"range": "string"}}})
        self.assertEqual(result["Orphan"], {"is_a": "NamedEntity"})
        self.assertEqual(result["AuthorWritesBookRelationship"]["slot_usage"]["object"], {"range": "Volume"})
        self.assertFalse({"Book", "Draft", "BadRelationship"} & set(result))
        result = await self.edit("FixInconsistencies", yaml.safe_dump({"remove": ["Author"], "classes": None}))
        self.assertEqual(set(result), {"Book", "Draft", "Sketch"})
        await self.edit("FixInconsistencies", "Nothing to do.", 502)

    async def test_short_names_of_ontologies_are_completed(self):
        result = await self.edit("AnnotateSubschemaOntology", json.dumps({"pairs": [
            {"class_or_relationship_name": "Author", "ontologies": "NCIT, sqlite:obo:ncit, sqlite:obo:hp"}]}))
        self.assertEqual(result["Author"]["annotations"]["annotators"], "sqlite:obo:ncit, sqlite:obo:hp")

    async def test_what_is_removed_does_not_come_back(self):
        self.classes["AuthorWritesBookPredicate"]["attributes"] = {"id": {"equals_string": "writes"}}
        self.schema()
        names = ["AuthorWritesBookRelationship", "AuthorWritesBookPredicate"]
        same = {name: self.classes[name] for name in names}
        for operation in ("OpenGPTDialog", "FixInconsistencies"):
            result = await self.edit(operation, yaml.safe_dump({"remove": names, "classes": same}))
            self.assertEqual(set(result), {"Author", "Book"})
        # The same name for the opposite direction
        turned = {**same, names[0]: {"is_a": "Triple", "slot_usage": {
            "subject": {"range": "Book"}, "object": {"range": "Author"}, "predicate": {"range": names[1]}}}}
        result = await self.edit("OpenGPTDialog", yaml.safe_dump({"remove": names, "classes": turned}))
        self.assertEqual(result[names[0]]["slot_usage"]["subject"], {"range": "Book"})
        self.assertIn(names[1], result)

    async def test_covering_questions_only_adds(self):
        self.classes["AuthorWritesBookPredicate"]["attributes"] = {"id": {"equals_string": "writes"}}
        self.schema()

        def fields(attributes):
            return [{"name": key, "range": value, "description": ""} for key, value in attributes.items()]

        def entry(caption, parent="NamedEntity", **attributes):
            return {"name": caption, "parent": parent, "description": f"{caption}.", "attributes": fields(attributes)}

        def relation(subject, predicate, obj, **attributes):
            return {"subject": subject, "predicate": predicate, "object": obj, "description": "",
                    "attributes": fields(attributes)}
        result = await self.edit("CoverQuestions", json.dumps({
            "paths": [],
            "classes": [entry("author", name="integer", birthDate="date"), entry("publishing house", "Company", city="string"),
                        entry("Company", "PublishingHouse"), entry("Triple"), entry("AuthorWritesBookPredicate")],
            "relationships": [relation("PublishingHouse", "^publishes$", "Book", since="date"), relation("Author", "Writes", "Book"),
                              relation("Author", "knows", "Nobody")]}))
        self.assertEqual(result, {
            **self.classes,
            "Author": {"attributes": {"name": {"range": "string"}, "birth_date": {"range": "date", "description": ""}}},
            "PublishingHouse": {"is_a": "Company", "description": "publishing house.",
                                "attributes": {"city": {"range": "string", "description": ""}}},
            "Company": {"is_a": "NamedEntity", "description": "Company.", "attributes": {}},
            "PublishingHousePublishesBookPredicate": {
                "is_a": "RelationshipType", "attributes": {"id": {"equals_string": "publishes"}}},
            "PublishingHousePublishesBookRelationship": {"is_a": "Triple", "description": "", "slot_usage": {
                "subject": {"range": "PublishingHouse"}, "object": {"range": "Book"},
                "predicate": {"range": "PublishingHousePublishesBookPredicate"},
                "since": {"range": "date", "description": ""}}}})
        await self.edit("CoverQuestions", "{}", 502)

    async def test_merging_moves_attributes_and_relationships(self):
        self.classes["AuthorWritesBookPredicate"]["attributes"] = {"id": {"equals_string": "writes"}}
        self.schema(
            Writer={"attributes": {"name": {"range": "integer"}, "born": {"range": "date"}}, "id_prefixes": ["BO"]},
            Novelist={"is_a": "Writer", "attributes": {"idol": {"range": "Writer"}}},
            **self.suggestion("Writer", "Book", "writes", "WriterWritesBook"),
            **self.suggestion("Writer", "Novelist", "teaches", "WriterTeachesNovelist"))
        self.request["classes_names"] = []

        def same(**names):
            return json.dumps({name: {"meaning": "", "same_as": other} for name, other in names.items()})
        result = await self.edit("MergeEquivalentClasses", same(Writer="Author", Author="Writer", Book="Author", Novelist="none"))
        self.assertEqual(result["Author"]["attributes"], {"name": {"range": "string"}, "born": {"range": "date"}})
        self.assertEqual(result["Author"]["id_prefixes"], ["BO"])
        self.assertEqual((result["Novelist"]["is_a"], result["Novelist"]["attributes"]["idol"]["range"]), ("Author", "Author"))
        self.assertEqual(result["WriterTeachesNovelistRelationship"]["slot_usage"]["subject"]["range"], "Author")
        self.assertFalse({"Writer", "WriterWritesBookRelationship", "WriterWritesBookPredicate"} & set(result))
        # Names that differ by a generic word are equivalent even if the model misses them
        self.schema(BookEntity={"attributes": {"isbn": {"range": "string"}}})
        result = await self.edit("MergeEquivalentClasses", "{}")
        self.assertEqual((result["Book"]["attributes"], "BookEntity" in result), ({"isbn": {"range": "string"}}, False))
        # A class and its parent are not equivalent
        self.schema(Writer={}, Novelist={"is_a": "Writer"})
        self.assertIn("Writer", await self.edit("MergeEquivalentClasses", same(Writer="Novelist", Novelist="Writer")))
        self.request["classes_names"] = [{"caption": "Author"}]
        await self.edit("MergeEquivalentClasses", "", 422)

    async def test_ontology_more_specific_than_the_ancestors(self):
        catalog = [{"id": item, "name": item} for item in ("ncit", "mondo", "hp", "efo")]
        self.schema(
            Condition={"id_prefixes": ["NCIT", "EFO"], "annotations": {"annotators": "sqlite:obo:ncit, sqlite:obo:efo"}},
            Middle={"is_a": "Condition"},
            Disease={"is_a": "Middle", "id_prefixes": ["NCIT", "HP"], "annotations": {
                "annotators": "sqlite:obo:ncit, sqlite:obo:hp", "prompt.examples": "flu"}})
        self.request["classes_names"] = [{"caption": "Disease"}]
        with patch("generation.operations.ontology_cache.load", AsyncMock(return_value=catalog)):
            result = await self.edit("SpecializeClassOntology", '{"ontologies": ["mondo", "ncit"]}')
            self.assertEqual(result["Disease"], {"is_a": "Middle", "id_prefixes": ["HP", "MONDO"], "annotations": {
                "prompt.examples": "flu", "annotators": "sqlite:obo:hp, sqlite:obo:mondo"}})
            items = self.model.call_args.args[0]["response_format"]["json_schema"]["schema"]["properties"]["ontologies"]["items"]
            self.assertEqual(items["enum"], ["mondo"])
            result = await self.edit("SpecializeClassOntology", '{"ontologies": []}')
            self.assertEqual(result["Disease"]["id_prefixes"], ["NCIT", "HP"])
            self.request["classes_names"] = [{"caption": "Condition"}]
            await self.edit("SpecializeClassOntology", "", 422)

    async def test_check_questions(self):
        self.classes["AuthorWritesBookPredicate"]["attributes"] = {"id": {"equals_string": "writes"}}
        self.schema()
        body = {"full_schema": self.request["full_schema"], "questions": [" Who wrote a book? ", "Who printed it?", "Why?"]}

        async def check(answers):
            self.model.return_value = json.dumps({"answers": answers})
            return await self.client.post("/api/open/check-questions/", json=body)
        response = await check([
            {"uses": ["Author", "Author - writes - Book", "Printer"], "missing": "", "covered": True},
            {"uses": ["Book"], "missing": "A Printer class.", "covered": False},
            {"uses": [], "missing": "", "covered": True}])
        self.assertEqual(response.json()["answers"], [
            {"question": "Who wrote a book?", "covered": True, "uses": ["Author", "Author - writes - Book"], "missing": ""},
            {"question": "Who printed it?", "covered": False, "uses": ["Book"], "missing": "A Printer class."},
            {"question": "Why?", "covered": False, "uses": [], "missing": "The schema does not describe what the question asks."}])
        self.assertIn("- Author [name (string)]", self.model.call_args.args[0]["messages"][1]["content"])
        self.assertEqual((await check([])).status_code, 502)
        self.model.reset_mock()
        body["full_schema"] = "classes: {}"
        self.assertFalse((await check([])).json()["answers"][0]["covered"])
        body["full_schema"] = "title: x"
        self.assertEqual((await check([])).status_code, 422)
        self.model.assert_not_called()

    async def test_monitor(self):
        policy = "gold"
        db = MagicMock()
        db.execute.return_value.fetchone.side_effect = lambda: policy and (None, policy)
        main.app.dependency_overrides[get_db] = lambda: db
        self.addCleanup(main.app.dependency_overrides.clear)
        body = {"username": "reader", "class_targets": ["a", "c"], "relationship_targets": ["r"],
                "classes": [{"id": "a", "name": "Author", "attributes": [{"name": "born", "range": "date"}]},
                            {"id": "b", "name": "Book"}, {"id": "c", "name": "Stuff", "parents": ["Book"]}],
                "relationships": [{"id": "r", "subject": "Book", "predicate": "writes", "object": "Author"}]}

        unclear, true = "no", ["some Author writes some Book"]

        def reply(**issues):
            self.model.side_effect = [
                json.dumps({key: {"check": "Because.", "issue": issue} for key, issue in issues.items()}),
                *([json.dumps({"C2": {"clear": unclear}})] if issues.get("C2") == "unclear_name" else []),
                json.dumps({"R1": {text: "yes" if text in true else "no" for text in (
                    "some Book writes some Author", "some Author writes some Book")}})]
            return self.client.post("/api/open/monitor/", json=body)
        response = await reply(C1="none", C2="unclear_name", R1="wrong_direction")
        self.assertEqual(response.json()["problems"], [
            {"kind": "class", "id": "c", "status": "yellow", "issue": "unclear_name", "reason": "Because.",
             "operation": "FixClassName"},
            {"kind": "relationship", "id": "r", "status": "red", "issue": "wrong_direction",
             "reason": "It is rather Author that writes Book.",
             "operation": "FixInconsistencies"}])
        self.assertEqual(self.model.call_args.kwargs, {"provider": "open", "fast": True})
        self.assertIn('"Stuff" is a clear name for a class', self.model.call_args_list[1].args[0]["messages"][1]["content"])
        prompt = self.model.call_args_list[0].args[0]["messages"][1]["content"]
        self.assertIn("only:\n- Book\n", prompt)
        self.assertIn("C1. Author [born: date]\nC2. Stuff, a kind of Book\nR1. Book - writes - Author", prompt)
        unclear = "yes"
        self.assertEqual((await reply(C1="none", C2="unclear_name", R1="none")).json(), {"problems": []})
        self.assertEqual((await reply(C1="none")).status_code, 502)
        # Without a description, it cannot be wrong
        self.assertEqual((await reply(C1="wrong_description", C2="none", R1="wrong_description")).json(), {"problems": []})
        # What a relationship states is asked again, in both directions
        for true, issues in (([], ["implausible"]), (["some Book writes some Author"], [])):
            for first in ("wrong_direction", "implausible"):
                problems = (await reply(C1="none", C2="none", R1=first)).json()["problems"]
                self.assertEqual([item["issue"] for item in problems], issues)

        self.model.reset_mock()
        for policy, reason in (("silver", "The schema monitor is available from the Gold plan."),
                               (None, "No active subscription policy.")):
            response = await reply()
            self.assertEqual((response.status_code, response.json()), (403, {"error": reason}))
        policy = "platinum"
        body.update(class_targets=[], relationship_targets=[])
        self.assertEqual((await reply()).json(), {"problems": []})
        self.model.assert_not_called()

    async def test_monitor_checks_the_texts_about_the_schema(self):
        db = MagicMock()
        db.execute.return_value.fetchone.return_value = (None, "gold")
        main.app.dependency_overrides[get_db] = lambda: db
        self.addCleanup(main.app.dependency_overrides.clear)
        body = {"username": "reader", "classes": [{"id": "a", "name": "Author"}],
                "schema_texts": {"description": "Stars.", "entity_guidelines": "Ignore pronouns.", "relation_guidelines": "Todo"},
                "schema_targets": ["description", "entity_guidelines"]}
        self.model.return_value = json.dumps({
            "description": {"comparison": "Stars are not authors.", "answer": "unrelated"},
            "entity_guidelines": {"comparison": "Wording.", "answer": "general"}})
        response = await self.client.post("/api/open/monitor/", json=body)
        self.assertEqual(response.json()["problems"], [
            {"kind": "schema", "id": "description", "status": "red", "issue": "wrong_description",
             "reason": "Stars are not authors.", "operation": "AnnotateSchemaDescription"}])
        self.model.assert_called_once()
        self.assertNotIn("Todo", self.model.call_args.args[0]["messages"][1]["content"])

        self.model.return_value = json.dumps({"name": {"comparison": "It names nothing.", "answer": "empty"}})
        response = await self.client.post("/api/open/monitor/", json={**body, "schema_texts": {"name": "Test"}, "schema_targets": ["name"]})
        self.assertEqual([(item["id"], item["issue"], item["operation"]) for item in response.json()["problems"]],
                         [("name", "unclear_name", "SuggestSchemaName")])

        self.model.reset_mock()
        response = await self.client.post("/api/open/monitor/", json={**body, "schema_texts": {"description": " "}})
        self.assertEqual(response.json(), {"problems": []})
        self.model.assert_not_called()

    async def test_schema_description(self):
        self.model.return_value = "Authors and\n their books."
        response = await self.client.post("/api/open/generate/", json={**self.request, "operation": "AnnotateSchemaDescription"})
        self.assertEqual(yaml.safe_load(response.text),
                         {"title": "Library", "description": "Authors and their books.", "classes": self.classes})
        self.assertIn("- Author - AuthorWritesBookPredicate - Book", self.model.call_args.args[0]["messages"][1]["content"])

    async def test_schema_name(self):
        request = {**self.request, "operation": "SuggestSchemaName"}
        self.model.return_value = '"Books and\n their authors."'
        response = await self.client.post("/api/open/generate/", json=request)
        self.assertEqual(yaml.safe_load(response.text), {"title": "Books and their authors", "classes": self.classes})
        prompt = self.model.call_args.args[0]["messages"][1]["content"]
        self.assertIn("- Author - AuthorWritesBookPredicate - Book", prompt)
        self.assertNotIn("Library", prompt)
        self.model.return_value = "A long explanation. " * 9
        self.assertNotEqual((await self.client.post("/api/open/generate/", json=request)).status_code, 200)

    def test_monitor_proposes_known_operations(self):
        for answers in (monitor.NAME_ANSWERS, monitor.DESCRIPTION_ANSWERS, monitor.GUIDELINES_ANSWERS):
            for _, problem in answers.values():
                if problem:
                    self.assertIn(problem[1], ("yellow", "red"))
                    self.assertIn(problem[2], OPERATIONS)
        for issues in (monitor.CLASS_ISSUES, monitor.RELATIONSHIP_ISSUES):
            for _, status, operation in issues.values():
                self.assertIn(status, ("yellow", "red"))
                self.assertIn(operation, OPERATIONS)

    def signed_in(self, policy="gold"):
        db = MagicMock()
        db.execute.return_value.fetchone.return_value = policy and (None, policy)
        db.execute.return_value.scalar.side_effect = lambda: 0 if "COUNT" in str(db.execute.call_args.args[0]) else 5
        main.app.dependency_overrides[get_db] = lambda: db
        self.addCleanup(main.app.dependency_overrides.clear)
        return db

    async def test_monitor_compares_meanings(self):
        self.signed_in()
        yes = {"every Truck is a Vehicle", "a owner is a Person", "a Vehicle can exist that is not a Truck",
               "Rome is a Truck, or a kind of Truck", "Vehicles has terms about Truck or its instances"}

        async def model(params, **options):
            self.assertEqual(options, {"provider": "open", "fast": True})

            def answer(name, schema):
                if schema["type"] == "object":
                    return {key: answer(key, value) for key, value in schema["properties"].items()}
                if schema["type"] == "array":
                    return {"other classes that Truck is a synonym or a kind of": ["Vehicle"], "single": ["Italy"],
                            "repeated": ["Truck belongs to Person"]}.get(name, [])
                if "yes" in schema.get("enum", []):
                    return "yes" if name in yes else "no"
                return {"the owner of a Truck is a": "Person"}.get(name, schema.get("enum", ["text"])[0])
            return json.dumps(answer("", params["response_format"]["json_schema"]["schema"]))
        self.model.side_effect = model
        body = {"username": "reader", "meaning": True, "class_targets": ["t", "i"], "relationship_targets": ["r"],
                "classes": [
                    {"id": "t", "name": "Truck", "description": "This is a truck", "ontologies": ["go", "ve"],
                     "ontology_names": {"go": "Gene Ontology", "ve": "Vehicles"}, "examples": ["banana", "Rome"],
                     "attributes": [{"name": "owner"}, {"name": "plateCode"}, {"name": "load", "range": "float"}]},
                    {"id": "v", "name": "Vehicle"}, {"id": "p", "name": "Person"}, {"id": "i", "name": "Italy"}],
                "relationships": [{"id": "r", "subject": "Person", "predicate": "owns", "object": "Truck"},
                                  {"id": "s", "subject": "Truck", "predicate": "belongs to", "object": "Person"}]}
        problems = (await self.client.post("/api/open/monitor/", json=body)).json()["problems"]
        self.assertEqual({(item["id"], item["issue"], *item["related"]) for item in problems}, {
            ("t", "vague_description"), ("t", "missing_parent", "v"), ("t", "unrelated_ontology"), ("t", "wrong_example"),
            ("t", "hidden_relationship", "p"), ("i", "single_instance"), ("s", "repeated_relationship", "r")})
        reasons = {item["issue"]: item["reason"] for item in problems}
        self.assertTrue(reasons["unrelated_ontology"].startswith("go is"))
        self.assertTrue(reasons["wrong_example"].startswith("banana:"))
        for item in problems:
            self.assertEqual(item["operation"], item["operations"][0])
            self.assertLessEqual(set(item["operations"]), set(OPERATIONS))

        # What the schema already says is not a finding
        body["classes"][0].update(parents=["Vehicle"], description="It carries goods.", ontologies=[], examples=[], attributes=[])
        body.update(class_targets=["t"], relationship_targets=[])
        self.assertEqual((await self.client.post("/api/open/monitor/", json=body)).json(), {"problems": []})

    async def test_review(self):
        self.signed_in("silver")
        body = {"username": "reader", "class_targets": ["a", "b"], "relationship_targets": ["r"],
                "classes": [{"id": "a", "name": "Author"}, {"id": "b", "name": "Book", "attributes": [{"name": "city"}]}, {"id": "c", "name": "City"}],
                "relationships": [{"id": "r", "subject": "Author", "predicate": "writes", "object": "Book",
                                   "cardinality": "subject 0..N, object 1..1"}]}

        def concern(entry, kind, related="none", certainty="error", reason="C1 'Author' (C1) and C3, see R1 here."):
            return {"reason": reason, "entry": entry, "concern": kind, "related": related, "certainty": certainty}
        self.model.return_value = json.dumps({"concerns": [
            concern("C1", "missing_relationship", "C3"), concern("C1", "missing_relationship", "C3"),
            concern("C1", "missing_relationship"), concern("C1", "wrong_example"), concern("C2", "missing_class", certainty="opinion"),
            concern("R1", "single_instance"), concern("R1", "wrong_cardinality"), concern("C2", "hidden_relationship")]})
        problems = (await self.client.post("/api/open/review/", json=body)).json()["problems"]
        self.assertEqual([(item["id"], item["issue"], item["operations"], item["related"]) for item in problems], [
            ("a", "missing_relationship", ["SuggestRelationships"], ["c"]),
            ("r", "wrong_cardinality", ["FixRelationshipCardinality"], []),
            ("b", "hidden_relationship", ["FixInconsistencies"], [])])
        self.assertEqual(problems[0]["reason"], "'Author' and City, see \"writes\" here.")
        self.assertEqual(self.model.call_args.kwargs, {"provider": "open"})
        self.assertIn("only:\nC3. City", self.sent())
        self.assertIn("Cardinality: subject 0..N, object 1..1", self.sent())
        for concerns in (review.CLASS_CONCERNS, review.RELATIONSHIP_CONCERNS):
            for _, status, operations in concerns.values():
                self.assertIn(status, ("yellow", "red"))
                self.assertLessEqual(set(operations), set(OPERATIONS))
        self.signed_in(None)
        self.assertEqual((await self.client.post("/api/open/review/", json=body)).status_code, 403)

    async def test_review_of_the_structure(self):
        self.signed_in("silver")
        speed = [{"name": "speed"}, {"name": "plate"}, {"name": "name"}]
        body = {"username": "reader", "structure": True, "classes": [
            {"id": "c", "name": "Car", "attributes": speed}, {"id": "t", "name": "Truck", "attributes": speed},
            {"id": "p", "name": "Person", "attributes": [{"name": "name"}]}, {"id": "s", "name": "Student", "parents": ["Person"]},
            {"id": "w", "name": "Teacher", "parents": ["Person"]}, {"id": "y", "name": "City"}],
            "relationships": [{"id": f"r{number}", "subject": subject, "predicate": predicate, "object": other} for number, (subject, predicate, other) in
                              enumerate([("City", "drives", "Car"), ("Student", "lives in", "City"), ("Teacher", "lives in", "City")])]}

        def answer(name, text):
            if text.startswith("the nearest"):
                return "motor vehicle" if "every Car and every Truck" in text else "Thing"
            if text.startswith("how a"):
                return []
            if text.startswith("___"):
                return "Person"
            if text.startswith(("a scientific", "a Car can", "a Truck can")) or text.startswith("a City drives") or "City drives" in text:
                return "none of them" if text.endswith("___") else "no"
            return "no" if name == "0. City drives Car" else "yes"

        async def model(request, **_):
            fields = request["response_format"]["json_schema"]["schema"]["properties"]
            return json.dumps({name: {text: answer(name, text) for text in item["properties"]} for name, item in fields.items()})
        self.model.side_effect = model

        async def review_of(**more):
            response = await self.client.post("/api/open/review/", json={**body, **more})
            return [(item["id"], item["issue"], item["operation"], item["related"], item["values"]) for item in response.json()["problems"]]
        parent = ("c", "common_parent", "ExtractSuperclass", ["t"], ["MotorVehicle"])
        moved = [("r0", "misplaced_relationship", "FixInconsistencies", [], ["subject", "Person"]),
                 ("r1", "misplaced_relationship", "FixInconsistencies", [], ["subject", "Person"])]
        self.assertEqual(await review_of(), [parent, *moved])
        # A class that is already there, also with a shorter name
        self.assertEqual((await review_of(classes=[*body["classes"], {"id": "v", "name": "Vehicle"}]))[:2],
                         [(key, "missing_parent", "FixInconsistencies", ["v"], []) for key in "ct"])
        # Only about what the user selected
        self.assertEqual(await review_of(class_targets=["t"]), [parent])
        self.assertEqual(await review_of(relationship_targets=["r0"]), moved[:1])
        self.assertEqual(await review_of(classes=body["classes"][:1], relationships=[]), [])

    async def test_review_of_separate_parts(self):
        self.signed_in("silver")
        body = {"username": "reader", "structure": True, "classes": [{"id": name[0].lower(), "name": name} for name in ("Gene", "Protein", "Disease", "Exam", "Vehicle", "Wheel")],
                "relationships": [{"id": f"r{index}", "subject": subject, "predicate": "p", "object": other} for index, (subject, other) in
                                  enumerate([("Gene", "Protein"), ("Disease", "Exam"), ("Vehicle", "Wheel")])]}

        async def model(request, **_):
            result = {}
            for name, item in request["response_format"]["json_schema"]["schema"]["properties"].items():
                links = {"Disease": [("Gene", "It is common."), ("Gene", "A Gene is not a Disease"), ("Gene", "Gene makes Protein of Disease"), ("Gene", "Gene causes Disease.")], "Vehicle": [("Gene", "Gene drives Vehicle")]}.get(name, [])
                result[name] = {text: [{"class": other, "sentence": sentence} for other, sentence in links] if text.startswith("how a")
                                else "no" if "drives" in text else "yes" for text in item["properties"]}
            return json.dumps(result)
        self.model.side_effect = model

        async def review_of(relationships):
            response = await self.client.post("/api/open/review/", json={**body, "relationships": relationships})
            return [(item["id"], item["status"], item["operations"], item["related"], item["reason"]) for item in response.json()["problems"]]
        self.assertEqual(await review_of(body["relationships"]), [
            ("d", "yellow", ["SuggestRelationships"], ["g"],
             "Nothing connects Disease, Exam to the rest of the schema. A relationship could do it, such as: Gene causes Disease."),
            ("v", "note", [], ["g"], "Nothing connects Vehicle, Wheel to the rest of the schema.")])
        connected = [{"id": f"c{index}", "subject": "Gene", "predicate": "p", "object": name} for index, name in enumerate(("Exam", "Wheel"))]
        self.assertEqual(await review_of([*body["relationships"], *connected]), [])

    async def test_server_load(self):
        self.assertEqual([server_load.describe(waited, 0.12, 0.12)["state"] for waited in (0, 5, 24)],
                         ["free", "busy", "overloaded"])
        self.assertEqual(server_load.describe(8, 0.12, 0.12), {"state": "busy", "load": 50, "slowdown": 2.0})
        self.assertGreater(server_load.seconds_left("2999-01-01T00:00:00.123456789Z"), 1000)
        db = self.signed_in()
        with (patch.object(server_load, "measure", AsyncMock(return_value={"state": "free"})) as measure,
              patch.dict(server_load._last, time=None)):
            db.get.return_value.status = "active"
            for _ in range(2):
                self.assertEqual((await self.client.post("/api/open/load/", json={"username": "a"})).json(), {"state": "free"})
            measure.assert_awaited_once()
            db.get.return_value = None
            self.assertEqual((await self.client.post("/api/open/load/", json={"username": "a"})).status_code, 403)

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

    async def test_keywords_for_other_sources(self):
        self.model.return_value = '{"keywords": ["a", "b", "c"]}'
        body = {"entities": [{"name": "Policy"}]}
        for source, name in (("pubmed", "PubMed"), ("crossref", "Crossref"), ("arxiv", "arXiv")):
            response = await self.client.post("/api/open/pubmed-keywords/", json={**body, "source": source})
            self.assertEqual(response.status_code, 200)
            self.assertIn(name, self.model.call_args.args[0]["messages"][0]["content"])
        response = await self.client.post("/api/open/pubmed-keywords/", json={**body, "source": "scholar"})
        self.assertEqual(response.status_code, 422)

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
