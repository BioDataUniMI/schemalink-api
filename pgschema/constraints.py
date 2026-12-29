"""Constraints of a PG-Schema: ANTLR does not parse them, so they are read here and applied to the JSON."""
import re


def extract_constraints(input_pgs_code):
    """
    Separate the constraints from the PGS code, which is left "clean" for ANTLR.
    Return (clean_pgs_code, constraints_section).
    """

    # find the first match of the pattern in input_pgs_code
    found_constraints = re.search(r'(,\s*)?(\bFOR\s+\(.*)', input_pgs_code, re.IGNORECASE | re.DOTALL)

    if found_constraints:
        constraints_block = found_constraints.group(2)

        last_brace = constraints_block.rfind('}')  # remove the brace
        if last_brace != -1:
            constraints_block = constraints_block[:last_brace].strip()

        clean_pgs_code = input_pgs_code[:found_constraints.start()] + "\n}"  # add the closing brace
        return clean_pgs_code, constraints_block

    return input_pgs_code, ""


def parse_constraints_to_json(constraints_block):

    constraints_list = []

    # split the FOR blocks
    pattern = r'\bFOR\s*\(([^)]+)\)\s*(.*?)(?=\s*(?:,\s*)?\bFOR|$)'
    matches = re.finditer(pattern, constraints_block, re.IGNORECASE | re.DOTALL)

    for m in matches:
        context = m.group(1).strip()  # e.g. x:persontype
        rule_str = m.group(2).strip()  # e.g. EXCLUSIVE MANDATORY SINGLETON x.id

        # extract the qualifiers
        qualifiers = []
        for q in ["EXCLUSIVE", "MANDATORY", "SINGLETON"]:
            if re.search(rf'\b{q}\b', rule_str):
                qualifiers.append(q)
                rule_str = re.sub(rf'\b{q}\b', '', rule_str).strip()

        # extract the clauses
        target = ""
        within_clause = None
        where_clause = None

        if re.search(r'\bWHERE\b', rule_str):
            rule_str, where_str = re.split(r'\bWHERE\b', rule_str, maxsplit=1)
            where_clause = where_str.strip()

        if re.search(r'\bWITHIN\b', rule_str):
            rule_str, within_str = re.split(r'\bWITHIN\b', rule_str, maxsplit=1)
            within_clause = within_str.strip()

        target = rule_str.strip()
        if target.endswith(','):
            target = target[:-1].strip()

        constraint_obj = {
            "context": context,
            "qualifiers": qualifiers,
            "target": target
        }
        if within_clause: constraint_obj["within"] = within_clause
        if where_clause: constraint_obj["where"] = where_clause

        constraints_list.append(constraint_obj)
    return constraints_list


def apply_property_constraints(json_schema, parsed_constraints, alias_table):
    """
    Apply the parsed constraints (identifiers, uniqueness and value comparisons)
    to the properties of the nodes.
    """
    for constraint in parsed_constraints:
        quals = set(constraint.get("qualifiers", []))
        context = constraint.get("context", "")
        target_string = constraint.get("target", "")
        within_clause = constraint.get("within")

        # Skip if the base context is missing (e.g. x:personType)
        if not context or ":" not in context:
            continue

        ctx_var, raw_type = [part.strip() for part in context.split(":", 1)]
        clean_type = raw_type.lower().replace("type", "")

        # 1. Check whether raw_type exists as an alias (e.g. "customertype")
        target_node_id = alias_table.get(raw_type.lower())

        def find_target_entity(schema, entity_id, entity_name):
            # 1. Search the nodes
            for n in schema.get("nodes", []):
                if entity_id and n.get("id") == entity_id:
                    return n
                elif not entity_id and n.get("caption", "").lower() == entity_name:
                    return n

            # 2. Search the relationships
            for r in schema.get("relationships", []):
                if entity_id and r.get("id") == entity_id:
                    return r
                elif not entity_id and (r.get("type", "").lower() == entity_name or r.get("original_type_name", "").lower().replace("type", "") == entity_name):
                    return r
            return None

        target_node = find_target_entity(json_schema, target_node_id, clean_type)

        if not target_node:
            continue

        # =========================================================
        # CASE 1: Numeric comparison (e.g. x.salary >= 0)
        # =========================================================
        if not within_clause and any(op in target_string for op in ['>=', '<=', '>', '<', '=', '!=']):

            conditions = re.split(r'\s+AND\s+', target_string, flags=re.IGNORECASE)

            for condition in conditions:
                comp_match = re.search(r'^\s*(\w+)\.(\w+)\s*(>=|<=|>|<|=|!=)\s*(.+?)\s*$', condition)

                if comp_match:
                    tgt_var, prop_name, operator, value_str = comp_match.groups()

                    if ctx_var == tgt_var:
                        try:
                            parsed_value = float(value_str) if '.' in value_str else int(value_str)
                        except ValueError:
                            parsed_value = value_str.strip("'\"")

                        constraint_obj = {
                            "on": prop_name,
                            "type": "property_value",
                            "operator": operator,
                            "value": parsed_value
                        }

                        if "constraints" not in target_node:
                            target_node["constraints"] = []
                        target_node["constraints"].append(constraint_obj)

                        if "MANDATORY" in quals and prop_name in target_node.get("properties", {}):
                            target_node["properties"][prop_name]["requiredType"] = "required"

        # =========================================================
        # CASE 2: Simple property (e.g. EXCLUSIVE x.id)
        # =========================================================
        elif "." in target_string and not within_clause:
            tgt_var, prop_name = [part.strip() for part in target_string.split(".", 1)]

            if ctx_var == tgt_var:
                is_exclusive = "EXCLUSIVE" in quals
                is_mandatory = "MANDATORY" in quals
                is_singleton = "SINGLETON" in quals

                properties = target_node.get("properties", {})
                if prop_name in properties:
                    if is_exclusive and is_mandatory and is_singleton:
                        properties[prop_name]["requiredType"] = "identifier"
                    elif is_exclusive:
                        properties[prop_name]["unique"] = True

        # =========================================================
        # CASE 3: Constraint without a dot (e.g. DISJOINT FROM)
        # =========================================================
        else:
            disjoint_match = re.search(r'\((\w+):\s*!(\w+)\)', target_string)

            if disjoint_match:
                tgt_var = disjoint_match.group(1)  # 'x'
                raw_disjoint_type = disjoint_match.group(2)  # 'employeeType'

                if ctx_var == tgt_var and "MANDATORY" in quals:
                    clean_disjoint_type = raw_disjoint_type.lower().replace("type", "")

                    # Use alias_table to find the disjoint node
                    disjoint_node_id = alias_table.get(raw_disjoint_type.lower())
                    disjoint_node = find_target_entity(json_schema, disjoint_node_id, clean_disjoint_type)

                    final_disjoint_caption = disjoint_node.get("caption") if disjoint_node else clean_disjoint_type.capitalize()
                    final_target_caption = target_node.get("caption", clean_type.capitalize())

                    constraint_obj = {
                        "type": "disjoint",
                        "node": final_disjoint_caption
                    }

                    # 1. Add the constraint to the node
                    if "constraints" not in target_node:
                        target_node["constraints"] = []
                    if constraint_obj not in target_node["constraints"]:
                        target_node["constraints"].append(constraint_obj)

                    # 2. Add the constraint to the other node
                    if disjoint_node:
                        reciprocal_constraint = {
                            "type": "disjoint",
                            "node": final_target_caption
                        }
                        if "constraints" not in disjoint_node:
                            disjoint_node["constraints"] = []
                        if reciprocal_constraint not in disjoint_node["constraints"]:
                            disjoint_node["constraints"].append(reciprocal_constraint)


def apply_semantic_constraints(json_schema, parsed_constraints):
    for constraint in parsed_constraints:
        context_raw = constraint.get("context", "")

        if ":" not in context_raw:
            continue

        # source node
        ctx_var, raw_type = [p.strip() for p in context_raw.split(":", 1)]
        clean_source_type = raw_type.lower().replace("type", "")

        quals = constraint.get("qualifiers", [])
        within = constraint.get("within", "")
        where = constraint.get("where", "")

        # =======================
        # CASE 1: Equality
        # =======================
        if "MANDATORY" in quals and within and where and "=" in where:
            target_match = re.search(r'(\w+):\s*(\w+)', within)
            where_match = re.search(r'(\w+)\.(\w+)\s*=\s*(\w+)\.(\w+)', where)

            if target_match and where_match:
                raw_target = target_match.group(2)
                v1, p1, v2, p2 = where_match.groups()

                source_prop = p1 if v1 == ctx_var else p2
                target_prop = p2 if v1 == ctx_var else p1

                # 1. Read the ACTUAL captions from the JSON, to avoid errors with composite nodes
                real_source_caption = raw_type.replace("type", "").capitalize()  # Fallback
                real_target_caption = raw_target.replace("type", "").capitalize()  # Fallback

                for node in json_schema.get("nodes", []):
                    orig_name = node.get("original_type_name", "").lower()
                    if orig_name == raw_type.lower():
                        real_source_caption = node.get("caption", "")
                    elif orig_name == raw_target.lower():
                        real_target_caption = node.get("caption", "")

                # 2. Build the constraints with the exact captions
                constraint_obj_source = {
                    "on": source_prop,
                    "type": "equal",
                    "target": f"{real_target_caption}.{target_prop}"
                }

                constraint_obj_target = {
                    "on": target_prop,
                    "type": "equal",
                    "target": f"{real_source_caption}.{source_prop}"
                }

                # 3. Assign the mirrored constraints to the right nodes
                for node in json_schema.get("nodes", []):
                    orig_name = node.get("original_type_name", "").lower()

                    # Apply to the source node
                    if orig_name == raw_type.lower():
                        if "constraints" not in node:
                            node["constraints"] = []
                        if constraint_obj_source not in node["constraints"]:
                            node["constraints"].append(constraint_obj_source)

                    # Apply to the mirrored target node
                    elif orig_name == raw_target.lower():
                        if "constraints" not in node:
                            node["constraints"] = []
                        if constraint_obj_target not in node["constraints"]:
                            node["constraints"].append(constraint_obj_target)

        # ==========================================
        # CASE 2: Cardinality
        # ==========================================
        elif within and not where:
            rel_match = re.search(r'\[(?:\w+\s*)?:\s*([^\]]+)\]', within)
            if rel_match:
                raw_rel_content = rel_match.group(1).strip()  # E.g. "friendType & Bestie?" or "responsibleType"

                if "&" in raw_rel_content:
                    parts = [p.strip() for p in raw_rel_content.split("&")]
                    base_rel = parts[0].lower().replace("type", "").capitalize()
                    target_prop = parts[1].replace("?", "").lower()
                else:
                    base_rel = raw_rel_content.lower().replace("type", "").capitalize()
                    target_prop = None

                if not target_prop:
                    # CASE A: Simple relationship
                    for rel in json_schema.get("relationships", []):
                        if rel.get("type", "").lower() == base_rel.lower():
                            if "SINGLETON" in quals:
                                rel["target_maximum_cardinality"] = 1
                            if "MANDATORY" in quals:
                                rel["target_minimum_cardinality"] = 1
                else:
                    # CASE B: Reified relationship
                    new_constraints = []

                    if "SINGLETON" in quals:
                        new_constraints.append({
                            "type": "max_cardinality",
                            "limit": 1,
                            "attributes": ["source"]
                        })

                    if "MANDATORY" in quals:
                        new_constraints.append({
                            "type": "min_cardinality",
                            "limit": 1,
                            "attributes": ["source"]
                        })

                    if "EXCLUSIVE" in quals:
                        new_constraints.append({
                            "type": "max_cardinality",
                            "limit": 1,
                            "attributes": ["target"]
                        })

                    reified_node_caption = target_prop.capitalize()

                    for c in new_constraints:
                        for node in json_schema.get("nodes", []):
                            if node.get("caption", "") == reified_node_caption:
                                if "constraints" not in node:
                                    node["constraints"] = []
                                if c not in node["constraints"]:
                                    node["constraints"].append(c)
    return
