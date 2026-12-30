"""Every operation on a realistic, complex schema, whatever the model replies. Without external services."""
import copy
import json
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

import httpx
import yaml

import main
from generation import descriptions, monitor, questions, review, service
from generation.operations import OPERATIONS
from generation.schema_edits import CORE_CLASSES, class_ancestors
from routers import generation

LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
ROLES = ("subject", "object", "predicate")


def relation(subject, name, obj, **more):
    key = subject + "".join(word.capitalize() for word in name.split()) + obj
    return {
        key + "Predicate": {"is_a": "RelationshipType", "attributes": {"id": {"equals_string": name}}},
        key + "Relationship": {"is_a": "Triple", "description": f"{subject} {name} {obj}.", "slot_usage": {
            "subject": {"range": subject, "minimum_cardinality": 0}, "object": {"range": obj},
            "predicate": {"range": key + "Predicate"}, **more}},
    }


def hospital():
    """Deep and multiple inheritance, parallel and reflexive relationships, accents, and entries left empty."""
    text = {"range": "string"}
    return {
        "Agent": {"is_a": "NamedEntity", "abstract": True, "attributes": {"id": {"identifier": True, "range": "string"}}},
        "Person": {"is_a": "Agent", "description": "A human: patient, \"carer\" or both.", "id_prefixes": ["NCIT"],
                   "annotations": {"annotators": "sqlite:obo:ncit", "prompt.examples": "Ada Rossi, Seán O'Brien"},
                   "attributes": {"full_name": {**text, "required": True, "description": "First name, then last name."},
                                  "città": text, "languages": {**text, "multivalued": True}}},
        "Patient": {"is_a": "Person", "attributes": {"admitted_on": {"range": "date"}, "age": {"range": "integer"}}},
        "Professional": {"is_a": "Person", "abstract": True, "attributes": {"licence": text}},
        "Physician": {"is_a": "Professional", "description": "", "attributes": {"specialty": text}},
        "Nurse": {"is_a": "Professional", "attributes": None},
        "Researcher": {"is_a": "Person", "attributes": {"orcid": text}},
        "PhysicianScientist": {"is_a": "Physician", "mixins": ["Researcher"]},
        "Disease": {"is_a": "NamedEntity", "description": "An illness.", "annotations": {"annotators": "sqlite:obo:mondo"}},
        "COVID19": {"is_a": "Disease"},
        "Treatment": {"attributes": {"given_to": {"range": "Patient"}, "dose": {"range": "float", "description": "In mg."}}},
        "Ward": {},
        **relation("Physician", "treats", "Patient"), **relation("Physician", "discharges", "Patient", on={"range": "date"}, why={**text, "description": "Why."}),
        **relation("Patient", "treated by", "Physician"), **relation("Person", "has contact with", "Person"),
        **relation("Patient", "admitted to", "Ward"), **relation("Patient", "diagnosed with", "Disease"),
        **relation("Treatment", "treats", "Disease"),
    }


def as_text(classes):
    return yaml.safe_dump({"title": "Hospital", "classes": classes}, allow_unicode=True)


PAIR_KEYS = {"class_or_relationship_name": "Patient", "class_or_predicate_old_name": "Patient", "class_or_predicate_new_name": "Person",
             "description": "Who is ill.", "ontologies": "hp", "examples": "Ada"}
# What a model can write in place of an answer
REPLIES = {
    "empty": "", "blank": " \n\t", "a refusal": "I'm sorry, but I can't help with that.", "null": "null", "a number": "42", "a list": "- Patient\n- Ward",
    "cut": "classes:\n  Patient:\n    attributes: {age: {range: \"int", "an empty object": "{}", "no classes": "classes:", "classes in a list": "classes: [Patient]",
    "empty blocks": "classes:\n  Patient:\n  Ward:\n  PatientAdmittedToWardRelationship:\n",
    "blocks that are text": "classes:\n  Patient: a sick person\n  New: something\n",
    "empty sections": "classes:\n  Patient: {attributes: , slot_usage: , annotations: }\n  PatientAdmittedToWardRelationship: {is_a: Triple, slot_usage: }\n",
    "attributes in a list": "classes:\n  Patient: {attributes: [age, name]}\n  PatientAdmittedToWardRelationship: {slot_usage: [on]}\n",
    "empty attributes": "classes:\n  Patient: {attributes: {age: , weight: }}\n  PatientAdmittedToWardRelationship: {slot_usage: {subject: , on: }}\n",
    "cycle": "classes:\n  Patient: {is_a: Patient}\n  Person: {is_a: PhysicianScientist}\n",
    "an unknown parent": "classes:\n  Patient: {is_a: Alien}\n  Child: {is_a: Alien}\n",
    "a relationship to nothing": yaml.safe_dump({"classes": relation("Patient", "abducted by", "Alien")}),
    "a relationship with parts missing": "classes:\n  XRelationship: {is_a: Triple, slot_usage: {subject: {range: Patient}, object: Ward}}\n",
    "everything removed": yaml.safe_dump({"remove": list(hospital()), "classes": {}}),
    "names swapped": "rename: {Patient: Person, Ward: Patient, Missing: X}\nclasses: {}\n",
    "a fence": "```yaml\nclasses:\n  Patient:\n    description: Who is ill.\n```",
    "Unicode": "classes:\n  Patient: {description: \"患者 🏥 è ‘malato’\"}\n",
    "pairs": json.dumps({"pairs": [PAIR_KEYS, {**PAIR_KEYS, "class_or_relationship_name": "Alien", "class_or_predicate_old_name": "Alien"}]}),
    "incomplete pairs": json.dumps({"pairs": [{}, {"class_or_relationship_name": "Patient"}]}),
    "null pairs": json.dumps({"pairs": [dict.fromkeys(PAIR_KEYS), {**dict.fromkeys(PAIR_KEYS), "class_or_relationship_name": "Patient", "class_or_predicate_old_name": "Patient"}]}),
    "pairs that are not pairs": json.dumps({"pairs": ["Patient", 3]}), "no list of pairs": json.dumps({"pairs": None}),
}


class RealisticSchemas(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        # An error that is not handled must fail the test
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test")
        self.addAsyncCleanup(self.client.aclose)
        self.classes = hospital()
        self.text = as_text(self.classes)
        self.model = AsyncMock()
        chroma = AsyncMock()
        chroma.get_collection.return_value.query.return_value = {"ids": [[]]}
        for mocked in (
            *(patch.object(module, "complete", self.model) for module in (service, descriptions, monitor, questions, review, generation)),
            patch.object(service, "embed", AsyncMock(return_value=[[1.0]])),
            patch.object(service, "describe_from_ontologies", AsyncMock(return_value={})),
            patch.object(service.chromadb, "AsyncHttpClient", AsyncMock(return_value=chroma)),
        ):
            mocked.start()
            self.addCleanup(mocked.stop)

    async def send(self, operation, reply, classes=("Patient",), associations=("PatientAdmittedToWard",), schema=None):
        self.model.return_value = reply
        return await self.client.post("/api/open/generate/", json={
            "operation": operation, "prompt": "Do it.", "classes_names": [{"caption": name} for name in classes], "associations_names": list(associations),
            "full_schema": self.text if schema is None else as_text(schema)})

    async def edit(self, operation, reply, **selection):
        response = await self.send(operation, reply if isinstance(reply, str) else yaml.safe_dump(reply), **selection)
        self.assertEqual(response.status_code, 200, response.text)
        return yaml.load(response.text, LOADER)["classes"]

    def assert_sound(self, classes):
        """What the editor needs to draw the schema."""
        for name, block in classes.items():
            self.assertIsInstance(block or {}, dict, name)
            block = block or {}
            if block.get("is_a") is not None:
                self.assertIn(block["is_a"], set(classes) | CORE_CLASSES, name)
            self.assertNotIn(name, class_ancestors(classes, name), "Circular inheritance")
            for section in ("attributes", "slot_usage"):
                self.assertIsInstance(block.get(section) or {}, dict, name)
            if block.get("is_a") == "Triple":
                for role in ROLES:
                    self.assertIn(((block.get("slot_usage") or {}).get(role) or {}).get("range"), classes, f"{role} of {name}")

    async def test_no_reply_breaks_the_schema(self):
        for operation in OPERATIONS:
            if operation == "Generate":
                continue
            for title, reply in REPLIES.items():
                with self.subTest(operation=operation, reply=title):
                    response = await self.send(operation, reply)
                    # The reply is used or refused, and some selections do not suit the operation
                    self.assertIn(response.status_code, (200, 422, 502), response.text)
                    if response.status_code == 200:
                        self.assert_sound(yaml.load(response.text, LOADER)["classes"])

    async def test_operations_on_one_entry_leave_the_others_alone(self):
        everything = {name: {**(block or {}), "description": "Changed."} for name, block in self.classes.items()}
        for operation, spec in OPERATIONS.items():
            if spec.selection is None or operation in ("ExtractSuperclass", "MergeEquivalentClasses"):
                continue
            with self.subTest(operation):
                response = await self.send(operation, yaml.safe_dump({"classes": copy.deepcopy(everything)}))
                if response.status_code != 200:
                    continue
                result = yaml.load(response.text, LOADER)["classes"]
                changed = {name for name, block in self.classes.items() if result.get(name) != block}
                self.assertLessEqual(changed, {"Patient"} if spec.selection == "class" else {
                    "PatientAdmittedToWardRelationship", "PatientAdmittedToWardPredicate"})

    async def test_renaming_a_class_used_everywhere(self):
        result = await self.edit("FixClassName", "Sick Person")
        self.assertNotIn("Patient", yaml.safe_dump([block for name, block in result.items() if "is_a" not in (block or {})]))
        self.assertEqual(result["Treatment"]["attributes"]["given_to"]["range"], "SickPerson")
        self.assertEqual(result["PatientTreatedByPhysicianRelationship"]["slot_usage"]["subject"]["range"], "SickPerson")
        self.assert_sound(result)

    async def test_removing_a_class_in_the_middle_of_a_hierarchy(self):
        result = await self.edit("FixInconsistencies", {"remove": ["Physician"]})
        self.assertEqual((result["PhysicianScientist"]["is_a"], result["PhysicianScientist"]["mixins"]), ("Professional", ["Researcher"]))
        self.assertFalse([name for name in result if name.startswith("PhysicianTreats") or name == "PatientTreatedByPhysicianRelationship"])
        self.assertIn("PatientAdmittedToWardRelationship", result)
        self.assert_sound(result)

    async def test_what_cannot_be_kept_is_undone(self):
        reply = {"Patient": {"is_a": "Alien", "description": "Who is ill."}, "Person": {"is_a": "PhysicianScientist"},
                 "PatientAdmittedToWardRelationship": {"is_a": "Triple", "slot_usage": {"object": None, "bed": {"range": "integer"}}}}
        result = await self.edit("AddAttributesToClass", {"classes": reply})
        self.assertEqual((result["Patient"]["is_a"], result["Patient"]["description"]), ("Person", "Who is ill."))
        result = await self.edit("FixInconsistencies", {"classes": reply})
        self.assertEqual(result["Person"]["is_a"], "Agent")
        # A circle that was already there does not prevent another correction
        schema = {**self.classes, "Person": {**self.classes["Person"], "is_a": "Nurse"}}
        result = await self.edit("FixClassDescription", "Who is ill.", schema=schema)
        self.assertEqual(result, {**schema, "Patient": {**schema["Patient"], "description": "Who is ill."}})
        result = await self.edit("FixInconsistencies", {"classes": {"Person": {"is_a": "Agent"}}}, schema=schema)
        self.assert_sound(result)

    async def test_a_large_selection(self):
        names = [f"Record{index}" for index in range(300)]
        schema = {**self.classes, **{name: {"description": "A record. " * 30} for name in names}}
        reply = json.dumps({"pairs": [{"class_or_relationship_name": name, "description": f"The {name}."} for name in names]})
        result = await self.edit("FixClassesAndAssociationsDescription", reply, classes=names, associations=(), schema=schema)
        self.assertEqual({result[name]["description"] for name in names}, {f"The {name}." for name in names})
        self.assertEqual({name: result[name] for name in self.classes}, self.classes)
        self.assertLess(len(self.model.call_args.args[0]["messages"][1]["content"]), 65_000)

    async def test_pg_schema_has_no_type_for_uris(self):
        link = {"homepage": {"range": "uriorcurie", "requiredType": "optional"}}
        graph = {"name": "Ward", "nodes": [{"id": key, "caption": caption, "properties": link} for key, caption in (("a", "Physician"), ("b", "Ward"))],
                 "relationships": [{"id": "r", "type": "leads", "fromId": "a", "toId": "b", "relationshipType": "ASSOCIATION", "properties": link}]}
        response = await self.client.post("/api/export/json-to-pgschema/", json={"graph_json": graph})
        self.assertEqual(response.status_code, 200, response.text)
        text = response.json()["pgschema_content"]
        self.assertEqual(text.count("OPTIONAL homepage STRING"), 3, text)
        self.assertNotIn("URIORCURIE", text.upper())

    async def test_pg_schema_of_disjoint_classes_drawn_in_the_editor(self):
        nodes = [{"id": key, "caption": caption, "properties": {"code": {"range": "string"}}, "constraints": []}
                 for key, caption in (("a", "Physician"), ("b", "Nurse"))]
        nodes[0]["constraints"] = [{"type": "disjoint", "node": "Nurse"}, {"on": "code", "type": "equal", "target": "Nurse.code"}]
        response = await self.client.post("/api/export/json-to-pgschema/", json={"graph_json": {"name": "Ward", "nodes": nodes, "relationships": []}})
        self.assertEqual(response.status_code, 200, response.text)
        text = response.json()["pgschema_content"]
        self.assertIn("FOR (x: physicianType) MANDATORY (x: !nurseType)", text)
        self.assertIn("WITHIN (y: nurseType)", text)
