"""
LinkML OO (Object-Oriented) to Visual Representation Translator
This module translates Object-Oriented LinkML YAML schemas into visual representation JSON format.
For extensibility, this is specifically for OO LinkML patterns. Other LinkML patterns may require separate translators.
"""

import numpy as np
import yaml
import json
from typing import Dict, Any, Optional, Union, List, Tuple, Set


def key_exists(dictionary: Dict, key: str) -> bool:
    """Check if a key exists in a dictionary."""
    return key in dictionary


def key_does_not_exist(dictionary: Dict, key: str) -> bool:
    """Check if a key does not exist in a dictionary."""
    return key not in dictionary


def str_to_bool(s: str) -> bool:
    """Convert string to boolean."""
    if isinstance(s, bool):
        return s
    return str(s).lower() == "true"


def _normalize_ontology_id(prefix: Any) -> str:
    """
    Normalize an ontology id/prefix into the format expected by the webapp.
    The webapp's rehydration logic supports plain ids like 'go' as well as 'HGNC'.
    """
    if prefix is None:
        return ""
    s = str(prefix).strip()
    if not s:
        return ""
    return s.lower()


def _to_ontology_obj(oid: str) -> Dict[str, Any]:
    """Build ontology object for webapp."""
    lower_id = oid.lower()
    return {
        "id": oid,
        "name": "",
        "description": "",
        "namespace": f"http://purl.obolibrary.org/obo/{oid.upper()}_",
        "annotator": f"sqlite:obo:{lower_id}",
    }


def extract_ontologies(entity_def: Any) -> List[Dict[str, Any]]:
    """Extract ontologies from id_prefixes or annotations.annotators."""
    if not isinstance(entity_def, dict):
        return []

    out_ids: List[str] = []

    # Prefer id_prefixes (LinkML-native)
    raw_prefixes = entity_def.get("id_prefixes", []) or []
    if isinstance(raw_prefixes, str):
        raw_prefixes = [raw_prefixes]
    if isinstance(raw_prefixes, list):
        for p in raw_prefixes:
            pid = _normalize_ontology_id(p)
            if pid:
                out_ids.append(pid)

    annotations = entity_def.get("annotations", {}) or {}
    annotators_raw = ""
    if isinstance(annotations, dict):
        annotators_raw = str(annotations.get("annotators", "") or "")
    for token in [t.strip() for t in annotators_raw.split(",")]:
        if not token:
            continue
        if ":" in token:
            token_id = token.split(":")[-1].strip()
        else:
            token_id = token
        pid = _normalize_ontology_id(token_id)
        if pid:
            out_ids.append(pid)

    # Stable unique order
    seen: Set[str] = set()
    deduped_ids: List[str] = []
    for x in out_ids:
        if x not in seen:
            seen.add(x)
            deduped_ids.append(x)

    return [_to_ontology_obj(oid) for oid in deduped_ids]


def extract_examples(entity_def: Any) -> List[str]:
    """Extract examples from LinkML `examples` or `annotations['prompt.examples']`."""
    if not isinstance(entity_def, dict):
        return []
    out: List[str] = []
    raw = entity_def.get("examples", []) or []
    if isinstance(raw, str):
        raw = [raw]
    if isinstance(raw, list):
        for e in raw:
            s = str(e).strip()
            if s:
                out.append(s)
    annotations = entity_def.get("annotations", {}) or {}
    if isinstance(annotations, dict):
        prompt_examples = str(annotations.get("prompt.examples", "") or "")
        for e in [t.strip() for t in prompt_examples.split(",")]:
            if e:
                out.append(e)
    # Stable unique order
    seen: Set[str] = set()
    deduped: List[str] = []
    for x in out:
        if x not in seen:
            seen.add(x)
            deduped.append(x)
    return deduped


def set_node(id: str, caption: str, style: Dict, properties: Dict, description: str, 
             position: Dict, entityType: str = "node", ontologies: Optional[list] = None, examples: Optional[list] = None):
    """Create a node template."""
    return {
        "id": id,
        "caption": caption,
        "style": style,
        "properties": properties,
        "description": description,
        "position": position,
        "entityType": entityType,
        "ontologies": ontologies or [],
        "examples": examples or []
    }


def set_property(klist: list, vlist: list) -> Dict:
    """Create properties dictionary from key and value lists."""
    props_out = {}
    p = len(klist)
    for q in range(p):
        props_out[klist[q]] = vlist[q]
    return props_out


def set_metadata(klist: list, vlist: list, exclude: Optional[str] = None) -> Dict:
    """Create metadata dictionary from key and value lists, excluding specified key."""
    mdata = {}
    p = len(klist)
    for q in range(p):
        if (klist[q] != exclude):
            mdata[klist[q]] = vlist[q]
    return mdata


def get_class_names(json_obj: Dict) -> list:
    """Get all class names from the JSON object."""
    return list(json_obj["classes"].keys())


def get_class_attr_names(class_name: str, json_obj: Dict) -> list:
    """Get attribute names for a specific class."""
    if key_exists(json_obj["classes"][class_name], "attributes"):
        return list(json_obj["classes"][class_name]["attributes"].keys())
    return []


def get_class_attr_name_field_keys(class_name: str, attr_name: str, json_obj: Dict) -> list:
    """Get field keys for a class attribute."""
    attr = json_obj["classes"][class_name]["attributes"][attr_name]
    if isinstance(attr, dict):
        return list(attr.keys())
    return []


def get_class_attr_name_field_val(class_name: str, attr_name: str, fname: str, json_obj: Dict) -> str:
    """Get a specific field value for a class attribute."""
    if not key_exists(json_obj["classes"][class_name], "attributes"):
        return ""
    if attr_name not in json_obj["classes"][class_name]["attributes"]:
        return ""
    
    attr = json_obj["classes"][class_name]["attributes"][attr_name]
    # Handle case where attribute is a string (shorthand for range)
    if isinstance(attr, str):
        if fname == "range":
            return str(attr)
        return ""
    # Handle case where attribute is a dict
    if isinstance(attr, dict):
        if fname == "range":
            return str(attr.get("range", json_obj.get("default_range", "string")))
        return str(attr.get(fname, ""))
    return ""


def find_node_by_caption(data: Dict, caption: str) -> Optional[Dict]:
    """Find a node by its caption."""
    for node in data.get('nodes', []):
        if node.get('caption') == caption:
            return node
    return None


def initialize_positions(num_nodes: int, width: int = 900, height: int = 600, fixed_nodes: Optional[Dict] = None) -> np.ndarray:
    """Generate initial random positions for non-fixed nodes."""
    positions = np.random.rand(num_nodes, 2) * [width, height]
    if fixed_nodes is not None:
        for idx, coord in fixed_nodes.items():
            positions[idx] = coord
    return positions


def compute_repulsion(positions: np.ndarray, repulsion_strength: float, node_radius: float, fixed_mask: np.ndarray) -> np.ndarray:
    """Calculate repulsion forces between nodes, considering their size."""
    num_nodes = len(positions)
    forces = np.zeros_like(positions)

    for i in range(num_nodes):
        if fixed_mask[i]:
            continue
        for j in range(num_nodes):
            if i == j:
                continue
            delta = positions[i] - positions[j]
            distance = np.linalg.norm(delta) + 1e-6
            min_distance = 4 * node_radius

            if distance < min_distance:
                force_magnitude = repulsion_strength / (distance ** 2) + 100
            else:
                force_magnitude = repulsion_strength / (distance ** 2)

            force_direction = delta / distance
            forces[i] += force_magnitude * force_direction

    return forces


def update_positions(positions: np.ndarray, forces: np.ndarray, width: int, height: int, fixed_mask: np.ndarray) -> np.ndarray:
    """Update node positions based on calculated forces."""
    for i in range(len(positions)):
        if not fixed_mask[i]:
            positions[i] += forces[i]
    positions = np.clip(positions, 0, [width, height])
    return positions


def calculate_node_positions(num_nodes: int, width: int = 900, height: int = 600, 
                             iterations: int = 100, repulsion_strength: float = 100, 
                             node_radius: float = 50, fixed_nodes: Optional[Dict] = None) -> Dict:
    """Generate positions for nodes, allowing some positions to be fixed."""
    if num_nodes <= 0:
        raise ValueError("The number of nodes must be greater than 0.")

    fixed_nodes = fixed_nodes or {}
    fixed_mask = np.array([i in fixed_nodes for i in range(num_nodes)])
    positions = initialize_positions(num_nodes, width, height, fixed_nodes)

    for _ in range(iterations):
        forces = compute_repulsion(positions, repulsion_strength, node_radius, fixed_mask)
        positions = update_positions(positions, forces, width, height, fixed_mask)

    return {i: {'x': float(positions[i, 0]), 'y': float(positions[i, 1])} for i in range(num_nodes)}


def set_relationship(id: str, type: str, fromId: str, toId: str, relationshipType: str = "ASSOCIATION",
                     entityType: str = "relationship", style: Optional[Dict] = None, properties: Optional[Dict] = None,
                     cardinality: str = "", description: str = "", ontologies: Optional[list] = None, examples: Optional[list] = None):
    """Create a relationship template."""
    return {
        "id": id,
        "type": type,
        "fromId": fromId,
        "toId": toId,
        "relationshipType": relationshipType,
        "entityType": entityType,
        "style": style or {},
        "properties": properties or {},
        "cardinality": cardinality,
        "description": description,
        "ontologies": ontologies or [],
        "examples": examples or []
    }


def nodeid_by_caption(nlist: list, caption: str) -> Optional[str]:
    """Find node ID by caption."""
    for k in range(len(nlist)):
        if nlist[k]["caption"] == caption:
            return nlist[k]["id"]
    return None


def find_position_by_id(entity_list: list, entity_id: str) -> Optional[int]:
    """Find position of an entity by its ID."""
    for i in range(len(entity_list)):
        if entity_list[i].get('id') == entity_id:
            return i
    return None


def get_cardinality(max_source, max_target: str) -> str:
    """Calculate cardinality from max_source and max_target."""
    if isinstance(max_target, str) and max_target.isdigit():
        if (int(max_target) > 1):
            max_target = 'N'
    if max_source == 'N' and max_target == 1:
        cardinality = 'ONE_TO_MANY'
    elif max_source == 1 and max_target == 'N':
        cardinality = 'MANY_TO_ONE'
    elif max_source == 'N' and max_target == 'N':
        cardinality = 'MANY_TO_MANY'
    elif max_source == 1 and max_target == 1:
        cardinality = 'ONE_TO_ONE'
    else:
        cardinality = 'UNKNOWN'
    return cardinality


def insert_into_dict(d: Dict, dkey: str, dvalue: Any) -> None:
    """
    Insert a value into a dictionary, creating a list if the key already exists.
    
    Args:
        d: Dictionary to modify
        dkey: Key to insert/update
        dvalue: Value to insert (will create list if key exists)
    """
    if dkey not in d:
        d[dkey] = dvalue
    elif isinstance(d[dkey], list):
        d[dkey].append(dvalue)
    else:
        d[dkey] = [d[dkey], dvalue]


def filter_dict_by_value_type(data: Dict, mode: int) -> Dict:
    """
    Filters a dictionary based on the type of its nested values.
    
    Parameters:
        data: The input dictionary.
        mode: If 1, return items where nested values are NOT lists.
              If 2, return items where nested values ARE lists.
    
    Returns:
        Filtered dictionary.
    """
    result = {}
    for key, subdict in data.items():
        if isinstance(subdict, dict):
            filtered_subdict = {
                k: v for k, v in subdict.items()
                if (mode == 1 and not isinstance(v, list)) or
                   (mode == 2 and isinstance(v, list))
            }
            if filtered_subdict:
                result[key] = filtered_subdict
    return result


def get_refs_to(json_obj: Dict) -> Dict:
    """Get references where inlined is False. Handles multiple attributes referencing the same class."""
    refs_to = {}
    n = get_class_names(json_obj)
    for i in range(len(n)):
        nprops = get_class_attr_names(n[i], json_obj)
        for j in range(len(nprops)):
            r_to = get_class_attr_name_field_val(n[i], nprops[j], 'range', json_obj)
            inlined_val = get_class_attr_name_field_val(n[i], nprops[j], 'inlined', json_obj) if key_exists(json_obj["classes"][n[i]]["attributes"][nprops[j]], 'inlined') else 'False'
            if ((r_to in n) and not (str_to_bool(inlined_val))):
                if (n[i] in refs_to.keys()):
                    insert_into_dict(refs_to[n[i]], r_to, nprops[j])
                else:
                    refs_to[n[i]] = {}
                    insert_into_dict(refs_to[n[i]], r_to, nprops[j])
    return refs_to


def get_refs_to_i(json_obj: Dict) -> Dict:
    """Get references where inlined is True. Handles multiple attributes referencing the same class."""
    refs_to_i = {}
    n = get_class_names(json_obj)
    for i in range(len(n)):
        nprops = get_class_attr_names(n[i], json_obj)
        for j in range(len(nprops)):
            r_to_i = get_class_attr_name_field_val(n[i], nprops[j], 'range', json_obj)
            inlined_val = get_class_attr_name_field_val(n[i], nprops[j], 'inlined', json_obj) if key_exists(json_obj["classes"][n[i]]["attributes"][nprops[j]], 'inlined') else 'False'
            if ((r_to_i in n) and (str_to_bool(inlined_val))):
                if (n[i] in refs_to_i.keys()):
                    insert_into_dict(refs_to_i[n[i]], r_to_i, nprops[j])
                else:
                    refs_to_i[n[i]] = {}
                    insert_into_dict(refs_to_i[n[i]], r_to_i, nprops[j])
    return refs_to_i


def get_referred_by(refs_to: Dict) -> Dict:
    """Get reverse references from refs_to."""
    referred_by = {}
    k = list(refs_to.keys())
    k_vals = list(refs_to.values())
    for i in range(len(k)):
        for j in range(len(k_vals[i])):
            this_class = list(k_vals[i].keys())[j]
            r_by = k[i]
            by_prop = list(k_vals[i].values())[j]
            if (this_class in referred_by.keys()):
                referred_by[this_class][r_by] = by_prop
            else:
                referred_by[this_class] = {r_by: by_prop}
    return referred_by


def get_referred_by_i(refs_to_i: Dict) -> Dict:
    """Get reverse references from refs_to_i."""
    referred_by_i = {}
    k = list(refs_to_i.keys())
    k_vals = list(refs_to_i.values())
    for i in range(len(k)):
        for j in range(len(k_vals[i])):
            this_class = list(k_vals[i].keys())[j]
            r_by_i = k[i]
            by_prop = list(k_vals[i].values())[j]
            if (this_class in referred_by_i.keys()):
                referred_by_i[this_class][r_by_i] = by_prop
            else:
                referred_by_i[this_class] = {r_by_i: by_prop}
    return referred_by_i


def get_not_ref_attr(json_obj: Dict, refs_to_keys: list) -> Dict:
    """Get attributes that are not references to other classes."""
    not_ref_attr = {}
    n = get_class_names(json_obj)
    for i in range(len(n)):
        nprops = get_class_attr_names(n[i], json_obj)
        for j in range(len(nprops)):
            r_to = get_class_attr_name_field_val(n[i], nprops[j], 'range', json_obj)
            if ((r_to not in n) and (n[i] in refs_to_keys)):
                if (n[i] in not_ref_attr.keys()):
                    not_ref_attr[n[i]][nprops[j]] = r_to
                else:
                    not_ref_attr[n[i]] = {nprops[j]: r_to}
    return not_ref_attr


def del_ref(ref_dict: Dict, ref_key: str, int_key: Optional[str] = None) -> Dict:
    """Delete dictionary elements."""
    if len(ref_dict[ref_key]) == 0:
        del ref_dict[ref_key]
    else:
        if int_key:
            del ref_dict[ref_key][int_key]
        else:
            del ref_dict[ref_key]
    return ref_dict


def group_keys_by_value_length(input_dict: Dict) -> Dict:
    """Group keys by the length of their values."""
    result = {}
    for key, value in input_dict.items():
        length = len(value)
        group_key = length if length < 3 else 3
        result.setdefault(group_key, []).append(key)
    return result


def find_key_index(key_list: list, target_key: str) -> Optional[int]:
    """Find index of a key in a list."""
    try:
        return key_list.index(target_key)
    except ValueError:
        return None


def check_size(container: Dict, element: str, threshold: int = 1):
    """Check if container size exceeds threshold."""
    try:
        size = len(container)
        if size > threshold:
            raise ValueError(f"{element} could be inline referred only by one node")
    except ValueError as e:
        print(f"Exception: {e}")


def get_subset_node_info(int_repr: Dict, current_node_caption: str, referred_val: str) -> Dict:
    """Get subset node information."""
    current_node_data = find_node_by_caption(int_repr, current_node_caption)
    if current_node_data is None:
        raise ValueError(f"Node not found for subset: {current_node_caption}")
    subset_node = {key: current_node_data[key] for key in ('id', 'caption')}
    subset_node['properties'] = {referred_val: current_node_data['properties'][referred_val]}
    return subset_node


def check_none_consistency(subset_node: Dict, subset_node2: Dict, referred_val: str) -> bool:
    """Check consistency between two subset nodes."""
    referred_caption = subset_node["properties"][referred_val]["range"]
    if subset_node["properties"][referred_val].get("minimum_cardinality"):
        minimum_consistency = (bool((subset_node["properties"][referred_val]["minimum_cardinality"] == 1) and (subset_node2["properties"][referred_val].get("required") == True)))
    else:
        minimum_consistency = (bool((subset_node["properties"][referred_val].get("minimum_cardinality", 0) == 0) and (subset_node2["properties"][referred_val].get("required") == False)))
    if key_exists(subset_node["properties"][referred_val], "maximum_cardinality"):
        if subset_node["properties"][referred_val]["maximum_cardinality"] == 1:
            maximum_consistency = (bool(subset_node2["properties"][referred_val].get("multivalued") == False))
        else:
            maximum_consistency = (bool(subset_node2["properties"][referred_val].get("multivalued") == True))
    else:
        maximum_consistency = (bool(subset_node2["properties"][referred_val].get("multivalued") == True))
    if (minimum_consistency and maximum_consistency):
        return True
    else:
        return False


def transform_case_1_1(subset_node: Dict, int_repr: Dict, referred_caption: str, referred_val: str, idr: int) -> Dict:
    """
    Transform case 1_1: simple directional relationship.
    """
    snprops = list(subset_node["properties"][referred_val].keys())
    rel_id = "n" + str(idr)
    from_node = subset_node["id"]
    to_node = nodeid_by_caption(int_repr["nodes"], referred_caption)
    type = referred_val
    int_repr["relationships"].append(set_relationship(rel_id, type, from_node, to_node))
    pos = find_position_by_id(int_repr["relationships"], rel_id)
    for j in range(len(snprops)):
        if (snprops[j] != "range"):
            int_repr["relationships"][pos][snprops[j]] = subset_node["properties"][referred_val][snprops[j]]
    if int_repr["relationships"][pos].get("multivalued"):
        first = 'N'
    else:
        first = 1
    if int_repr["relationships"][pos].get("maximum_cardinality"):
        second = int_repr["relationships"][pos]["maximum_cardinality"]
    else:
        second = 'N'  # if missing we suppose to be N
    int_repr["relationships"][pos]["cardinality"] = get_cardinality(first, second)
    int_repr["relationships"][pos]["navigation"] = "directional"
    pos = find_position_by_id(int_repr["nodes"], subset_node["id"])
    del int_repr["nodes"][pos]["properties"][referred_val]
    return int_repr


def transform_case_5_1(current_node_vals: Dict, current_node_data: Dict, int_repr: Dict, idr: int, 
                       nodes_to_skip: Optional[Set[str]] = None) -> Tuple[Dict, int]:
    """Reification case. Skips nodes that will become relationships."""
    if nodes_to_skip is None:
        nodes_to_skip = set()
    
    pos = find_position_by_id(int_repr["nodes"], current_node_data["id"])
    int_repr["nodes"][pos]["reification"] = True
    int_repr["nodes"][pos]["style"]["border-color"] = "#d33115"
    cnprops = list(current_node_vals.values())
    for i in range(len(cnprops)):
        target_caption = current_node_data["properties"][cnprops[i]]["range"]
        
        if target_caption in nodes_to_skip:
            del int_repr["nodes"][pos]["properties"][cnprops[i]]
            continue
        
        rel_id = "n" + str(idr)
        from_node = current_node_data["id"]
        to_node = nodeid_by_caption(int_repr["nodes"], target_caption)
        type = cnprops[i]
        int_repr["relationships"].append(set_relationship(rel_id, type, from_node, to_node))
        pos2 = find_position_by_id(int_repr["relationships"], rel_id)
        scnprops = list(current_node_data["properties"][cnprops[i]].keys())
        for j in range(len(scnprops)):
            if (scnprops[j] != "range"):
                int_repr["relationships"][pos2][scnprops[j]] = current_node_data["properties"][cnprops[i]][scnprops[j]]
        if int_repr["relationships"][pos2].get("multivalued"):
            first = 'N'
        else:
            first = 1
        if int_repr["relationships"][pos2].get("maximum_cardinality"):
            second = int_repr["relationships"][pos2]["maximum_cardinality"]
        else:
            second = 'N'  # if missing we suppose to be N
        int_repr["relationships"][pos2]["cardinality"] = get_cardinality(first, second)
        del int_repr["nodes"][pos]["properties"][cnprops[i]]
        idr += 1
    return int_repr, idr


def transform_case_1_4(subset_node: Dict, subset_node2: Dict, int_repr: Dict, referred_val: str, idr: int) -> Dict:
    """
    Transform case 1_4: bidirectional relationship.
    """
    snprops = list(subset_node["properties"][referred_val].keys())
    referred_caption = subset_node["properties"][referred_val]["range"]
    rel_id = "n" + str(idr)
    from_node = subset_node['id']
    to_node = subset_node2['id']
    type = referred_val
    int_repr["relationships"].append(set_relationship(rel_id, type, from_node, to_node))
    pos = find_position_by_id(int_repr["relationships"], rel_id)
    for j in range(len(snprops)):
        if (snprops[j] != "range"):
            int_repr["relationships"][pos][snprops[j]] = subset_node["properties"][referred_val][snprops[j]]
    try:
        if not (check_none_consistency(subset_node, subset_node2, referred_val)):
            raise ValueError(f"None consistency problems between nodes {from_node} and {to_node}")
    except ValueError as e:
        print(f"Exception: {e}")
    if int_repr["relationships"][pos].get("multivalued"):
        first = 'N'
    else:
        first = 1
    if int_repr["relationships"][pos].get("maximum_cardinality"):
        second = int_repr["relationships"][pos]["maximum_cardinality"]
    else:
        second = 'N'  # if missing we suppose to be N
    int_repr["relationships"][pos]["cardinality"] = get_cardinality(first, second)
    int_repr["relationships"][pos]["navigation"] = "none"
    s = find_position_by_id(int_repr["nodes"], subset_node["id"])
    del int_repr["nodes"][s]["properties"][referred_val]
    t = find_position_by_id(int_repr["nodes"], subset_node2["id"])
    del int_repr["nodes"][t]["properties"][referred_val]
    return int_repr


def transform_case_3_1(referred_by_i: Dict, current_node_caption: str, int_repr: Dict, referred_caption: str, referred_val: str, idr: int) -> Dict:
    """
    Transform case 3_1: inlined relationship transformation (cases 3_1 and 5_2).
    """
    current_node_data = find_node_by_caption(int_repr, current_node_caption)
    pos = find_position_by_id(int_repr["nodes"], current_node_data["id"])
    referred_by_i_caption = list(referred_by_i[current_node_caption].keys())[0]
    referred_by_i_val = list(referred_by_i[current_node_caption].values())[0]
    subset_node_referred_by_i = get_subset_node_info(int_repr, referred_by_i_caption, referred_by_i_val)
    rel_id = "n" + str(idr)
    from_node = nodeid_by_caption(int_repr["nodes"], referred_by_i_caption)
    to_node = nodeid_by_caption(int_repr["nodes"], referred_caption)
    type = referred_by_i_val
    int_repr["relationships"].append(set_relationship(rel_id, type, from_node, to_node))
    pos2 = find_position_by_id(int_repr["relationships"], rel_id)
    scnprops = list(current_node_data["properties"].keys())
    for j in range(len(scnprops)):
        if key_does_not_exist(int_repr["relationships"][0], 'properties'):
            int_repr["relationships"][pos2]["properties"] = {}
        if (scnprops[j] != referred_val):
            int_repr["relationships"][pos2]["properties"][scnprops[j]] = current_node_data["properties"][scnprops[j]]
    int_repr["relationships"][pos2]["inlined"] = False
    int_repr["relationships"][pos2]["required"] = subset_node_referred_by_i['properties'][referred_by_i_val]["required"]
    int_repr["relationships"][pos2]["multivalued"] = subset_node_referred_by_i['properties'][referred_by_i_val]["multivalued"]
    int_repr["relationships"][pos2]["minimum_cardinality"] = current_node_data["properties"][referred_val]["minimum_cardinality"]
    if key_exists(current_node_data["properties"][referred_val], "maximum_cardinality"):
        int_repr["relationships"][pos2]["maximum_cardinality"] = current_node_data["properties"][referred_val]["maximum_cardinality"]
    if int_repr["relationships"][pos2].get("multivalued"):
        first = 'N'
    else:
        first = 1
    if int_repr["relationships"][pos2].get("maximum_cardinality"):
        
        second = int_repr["relationships"][pos2]["maximum_cardinality"]
    else:
        second = 'N'  # if missing we suppose to be N
    int_repr["relationships"][pos2]["cardinality"] = get_cardinality(first, second)
    del int_repr["nodes"][pos]
    return int_repr


def transform_case_1_3(refs_to: Dict, current_node_caption: str, int_repr: Dict, idr: int) -> Dict:
    """
    Transform case 1_3: node with two references becomes a relationship (cases 1_3, 3_2 and 5_3).
    """
    current_node_data = find_node_by_caption(int_repr, current_node_caption)
    pos = find_position_by_id(int_repr["nodes"], current_node_data["id"])
    refs_to_1_referred_caption = list(refs_to[current_node_caption].keys())[0]
    refs_to_1_referred_val = list(refs_to[current_node_caption].values())[0]
    refs_to_2_referred_caption = list(refs_to[current_node_caption].keys())[1]
    refs_to_2_referred_val = list(refs_to[current_node_caption].values())[1]
    rel_id = "n" + str(idr)
    from_node = nodeid_by_caption(int_repr["nodes"], refs_to_1_referred_caption)
    to_node = nodeid_by_caption(int_repr["nodes"], refs_to_2_referred_caption)
    type = current_node_data["caption"].lower()
    int_repr["relationships"].append(set_relationship(rel_id, type, from_node, to_node))
    pos2 = find_position_by_id(int_repr["relationships"], rel_id)
    scnprops = list(current_node_data["properties"].keys())
    for j in range(len(scnprops)):
        if key_does_not_exist(int_repr["relationships"][0], 'properties'):
            int_repr["relationships"][pos2]["properties"] = {}
        if ((scnprops[j] != refs_to_1_referred_val) and (scnprops[j] != refs_to_2_referred_val)):
            int_repr["relationships"][pos2]["properties"][scnprops[j]] = current_node_data["properties"][scnprops[j]]
    int_repr["relationships"][pos2]["inlined"] = False
    int_repr["relationships"][pos2]["required"] = True if current_node_data["properties"][refs_to_1_referred_val]["minimum_cardinality"] else False
    if key_does_not_exist(current_node_data["properties"][refs_to_1_referred_val], "maximum_cardinality"):
        int_repr["relationships"][pos2]["multivalued"] = True
    else:
        if current_node_data["properties"][refs_to_1_referred_val]["maximum_cardinality"] > 1:
            int_repr["relationships"][pos2]["multivalued"] = True
        else:
            int_repr["relationships"][pos2]["multivalued"] = False
    int_repr["relationships"][pos2]["minimum_cardinality"] = current_node_data["properties"][refs_to_2_referred_val]["minimum_cardinality"]
    if key_exists(current_node_data["properties"][refs_to_2_referred_val], "maximum_cardinality"):
        int_repr["relationships"][pos2]["maximum_cardinality"] = current_node_data["properties"][refs_to_2_referred_val]["maximum_cardinality"]
    if int_repr["relationships"][pos2].get("multivalued"):
        first = 'N'
    else:
        first = 1
    if int_repr["relationships"][pos2].get("maximum_cardinality"):
       
        second = int_repr["relationships"][pos2]["maximum_cardinality"]
    else:
        second = 'N'  # if missing we suppose to be N
    int_repr["relationships"][pos2]["cardinality"] = get_cardinality(first, second)
    del int_repr["nodes"][pos]
    return int_repr


def json_fix(json_object: Dict) -> Dict:
    """
    Fix and normalize JSON object before translation.
    - Replace None with {}
    - Add missing name, title, description
    - Set defaults for range, inlined, inlined_as_list, minimum_cardinality
    """
    def replace_nulls(obj: Any) -> Any:
        """Helper to replace None with {} recursively."""
        if isinstance(obj, dict):
            return {k: replace_nulls(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [replace_nulls(item) for item in obj]
        elif obj is None:
            return {}
        else:
            return obj
    
    # Fix missing name, title and description
    first_level_keys = list(json_object.keys())
    if 'name' not in first_level_keys:
        json_object['name'] = ''
    if 'title' not in first_level_keys:
        json_object['title'] = ''
    if 'description' not in first_level_keys:
        json_object['description'] = ''
    
    # Replace nulls throughout the JSON
    json_object = replace_nulls(json_object)
    
    # Fix range and other attribute defaults
    for cname in get_class_names(json_object):
        if 'attributes' in json_object['classes'][cname]:
            for cattrname in get_class_attr_names(cname, json_object):
                cattrfieldskeys = get_class_attr_name_field_keys(cname, cattrname, json_object)
                if 'range' not in cattrfieldskeys:
                    json_object['classes'][cname]['attributes'][cattrname]['range'] = 'string'
                if ('range' in cattrfieldskeys and
                    get_class_attr_name_field_val(cname, cattrname, 'range', json_object) in get_class_names(json_object)):
                    if 'inlined' not in cattrfieldskeys:
                        json_object['classes'][cname]['attributes'][cattrname]['inlined'] = False
                    else:
                        if json_object['classes'][cname]['attributes'][cattrname]['inlined']:  # == True
                            if 'inlined_as_list' not in cattrfieldskeys:
                                json_object['classes'][cname]['attributes'][cattrname]['inlined_as_list'] = True
                    if 'minimum_cardinality' not in cattrfieldskeys:
                        json_object['classes'][cname]['attributes'][cattrname]['minimum_cardinality'] = 0
    
    return json_object


def init_translation(json_object: Dict) -> Dict:
    """Initialize the translation structure."""
    d_style = {
        "font-family": "sans-serif",
        "background-color": "#ffffff",
        "background-image": "",
        "background-size": "100%",
        "class-color": "#ffffff",
        "border-width": 4,
        "border-color": "#000000",
        "radius": 50,
        "class-padding": 5,
        "class-margin": 2,
        "outside-position": "auto",
        "class-icon-image": "",
        "class-background-image": "",
        "icon-position": "inside",
        "icon-size": 64,
        "class-name-position": "inside",
        "class-name-max-width": 200,
        "class-name-color": "#000000",
        "class-name-font-size": 50,
        "class-name-font-weight": "normal",
        "label-position": "inside",
        "label-display": "pill",
        "label-color": "#000000",
        "label-background-color": "#ffffff",
        "label-border-color": "#000000",
        "label-border-width": 4,
        "label-font-size": 40,
        "label-padding": 5,
        "label-margin": 4,
        "detail-position": "inline",
        "detail-orientation": "parallel",
        "arrow-width": 5,
        "arrow-color": "#000000",
        "margin-start": 5,
        "margin-end": 5,
        "margin-peer": 20,
        "attachment-start": "normal",
        "attachment-end": "normal",
        "relationship-icon-image": "",
        "type-color": "#000000",
        "type-background-color": "#ffffff",
        "type-border-color": "#000000",
        "type-border-width": 0,
        "type-font-size": 16,
        "type-padding": 5,
        "attribute-position": "outside",
        "attribute-alignment": "colon",
        "attribute-color": "#000000",
        "attribute-font-size": 16,
        "attribute-font-weight": "normal"
    }
    d_out = {
        "metadata": [],
        "nodes": [],
        "relationships": []
    }
    if key_exists(json_object, "metadata"):
        d_out["metadata"] = json_object["metadata"]
        if key_does_not_exist(json_object["metadata"], "style"):
            d_out["metadata"]["style"] = d_style
    else:
        mattrs = list(json_object.keys())
        mvals = list(json_object.values())
        d_out["metadata"] = set_metadata(mattrs, mvals, "classes")
        if key_does_not_exist(json_object, "style"):
            d_out["metadata"]["style"] = d_style
    n = list(json_object["classes"].keys())
    num_nodes = len(n)
    positions = calculate_node_positions(num_nodes)
    for i in range(len(n)):
        class_def = json_object["classes"].get(n[i], {}) or {}
        ontologies = extract_ontologies(class_def)
        examples = extract_examples(class_def)
        # Handle missing description robustly
        class_children = class_def.keys()
        if 'description' in class_children:
            d_out["nodes"].append(
                set_node(
                    "n" + str(i),
                    n[i],
                    {},
                    {},
                    class_def["description"],
                    positions[i],
                    ontologies=ontologies,
                    examples=examples,
                )
            )
        else:
            d_out["nodes"].append(
                set_node(
                    "n" + str(i),
                    n[i],
                    {},
                    {},
                    '',
                    positions[i],
                    ontologies=ontologies,
                    examples=examples,
                )
            )
        # Preserve tree_root for roundtrip
        if class_def.get("tree_root"):
            d_out["nodes"][-1]["tree_root"] = True
        
        # Preserve annotations dict for roundtrip (in addition to extracted ontologies/examples)
        if class_def.get("annotations"):
            d_out["nodes"][-1]["annotations"] = class_def["annotations"]

        # Handle classes that may not have attributes
        if key_exists(class_def, "attributes"):
            nprops = list(class_def["attributes"].keys())
            for j in range(len(nprops)):
                nattrs = list(class_def["attributes"][nprops[j]].keys())
                nvals = list(class_def["attributes"][nprops[j]].values())
                d_out["nodes"][i]["properties"][nprops[j]] = set_property(nattrs, nvals)
    return d_out


def enrich_relationships_with_predicate_metadata(int_repr: Dict[str, Any], json_object: Dict[str, Any]) -> None:
    """Attach ontologies/examples from *Predicate classes to relationships."""
    classes = (json_object.get("classes") or {}) if isinstance(json_object, dict) else {}
    if not isinstance(classes, dict):
        return
    for rel in int_repr.get("relationships", []) or []:
        if not isinstance(rel, dict):
            continue
        rel_type = rel.get("type")
        if not rel_type:
            continue
        predicate_name = f"{rel_type}Predicate"
        pred_def = classes.get(predicate_name)
        if isinstance(pred_def, dict):
            rel["ontologies"] = extract_ontologies(pred_def)
            rel["examples"] = extract_examples(pred_def)


def validate_relationships_have_nodes(int_repr: Dict) -> None:
    """Validate that all relationships reference existing nodes."""
    node_ids = {node["id"] for node in int_repr["nodes"]}
    for rel in int_repr["relationships"]:
        if rel.get("fromId") not in node_ids:
            raise ValueError(f"Relationship {rel.get('id')} references non-existent fromId: {rel.get('fromId')}")
        if rel.get("toId") not in node_ids:
            raise ValueError(f"Relationship {rel.get('id')} references non-existent toId: {rel.get('toId')}")


def get_visualization(repr: Dict) -> Dict:
    """Get visualization representation from internal representation."""
    
    my_copy = repr.copy()
    my_copy["style"] = repr["metadata"]["style"]
    my_copy["description"] = repr["metadata"].get("description", "")
    my_copy["license"] = "https://creativecommons.org/publicdomain/zero/1.0/"
    del my_copy["metadata"]
    return my_copy


def translate_linkml_oo(yaml_content: str, return_visual: bool = True) -> Dict[str, Any]:
    """Translate OO LinkML YAML to visual graph representation."""
    # Parse YAML to JSON
    json_object = yaml.safe_load(yaml_content)
    
    # Fix and normalize JSON object
    json_object = json_fix(json_object)
    
    # Initialize translation
    int_repr = init_translation(json_object)
    
    # Get references
    refs_to = get_refs_to(json_object)
    refs_to_i = get_refs_to_i(json_object)
    
    # Handle multiple references case (when a class has multiple attributes referencing the same class)
    refs_to_no_list = filter_dict_by_value_type(refs_to, 1)
    refs_to_list = filter_dict_by_value_type(refs_to, 2)
    
    # Start relationship IDs after node IDs to prevent ID conflicts
    # V2 starts from 0, but this causes node/relationship ID conflicts which breaks the frontend
    num_nodes = len(int_repr["nodes"])
    idr = num_nodes
    if (refs_to != refs_to_no_list):
        # Process multiple references first
        ncap = list(refs_to.keys())
        nvals = list(refs_to.values())
        for i in range(len(ncap)):
            for j in range(len(nvals[i])):
                incap = list(nvals[i].keys())[j]
                invals = list(nvals[i].values())[j]
                if isinstance(invals, list):
                    for k in range(len(invals)):
                        subset_node = get_subset_node_info(int_repr, ncap[i], invals[k])
                        referred_caption = incap
                        referred_val = invals[k]
                        int_repr = transform_case_1_1(subset_node, int_repr, referred_caption, referred_val, idr)
                        idr += 1
        refs_to = refs_to_no_list
    
    referred_by = get_referred_by(refs_to)
    referred_by_i = get_referred_by_i(refs_to_i)
    attrs = get_not_ref_attr(json_object, refs_to.keys())
    warning = {}
    
    refs_to_by_length = group_keys_by_value_length(refs_to)
    nodes_to_be_transformed: Set[str] = set(refs_to_by_length.get(2, []))
    
    # Main translation loop
    while ((refs_to) and (refs_to != warning)):
        refs_to_by_value_length = group_keys_by_value_length(refs_to)
        if key_exists(refs_to_by_value_length, 3):
            ncap = list(refs_to.keys())
            nvals = list(refs_to.values())
            for u in range(len(refs_to_by_value_length[3])):
                i = find_key_index(ncap, refs_to_by_value_length[3][u])
                current_node_caption = ncap[i]
                current_node_vals = nvals[i]
                if ((current_node_caption not in refs_to_i) and (current_node_caption not in referred_by_i)):
                    current_node_data = find_node_by_caption(int_repr, current_node_caption)
                    if current_node_data is None:
                        raise ValueError(f"Node not found: {current_node_caption}")
                    int_repr, idr = transform_case_5_1(current_node_vals, current_node_data, int_repr, idr, nodes_to_be_transformed)
                    del refs_to[current_node_caption]
                    if key_exists(warning, current_node_caption):
                        del warning[current_node_caption]
                else:
                    if key_exists(refs_to_i, current_node_caption):
                        if key_does_not_exist(warning, current_node_caption):
                            warning[current_node_caption] = current_node_vals
                    if key_exists(referred_by_i, current_node_caption):
                        if key_does_not_exist(warning, current_node_caption):
                            warning[current_node_caption] = current_node_vals
        else:
            if key_exists(refs_to_by_value_length, 2):
                ncap = list(refs_to.keys())
                nvals = list(refs_to.values())
                for u in range(len(refs_to_by_value_length[2])):
                    i = find_key_index(ncap, refs_to_by_value_length[2][u])
                    current_node_caption = ncap[i]
                    current_node_vals = nvals[i]
                    if key_exists(attrs, current_node_caption):
                        if key_exists(refs_to_i, current_node_caption):
                            int_repr = transform_case_1_3(refs_to, current_node_caption, int_repr, idr)
                            idr += 1
                            del_ref(refs_to, current_node_caption)
                            del_ref(refs_to_i, current_node_caption)
                            if key_exists(warning, current_node_caption):
                                del_ref(warning, current_node_caption)
                        else:
                            int_repr = transform_case_1_3(refs_to, current_node_caption, int_repr, idr)
                            idr += 1
                            del_ref(refs_to, current_node_caption)
                            if key_exists(warning, current_node_caption):
                                del_ref(warning, current_node_caption)
                    else:
                        int_repr = transform_case_1_3(refs_to, current_node_caption, int_repr, idr)
                        idr += 1
                        del_ref(refs_to, current_node_caption)
                        if key_exists(warning, current_node_caption):
                            del_ref(warning, current_node_caption)
            else:
                if key_exists(refs_to_by_value_length, 1):
                    ncap = list(refs_to.keys())
                    nvals = list(refs_to.values())
                    already_covered_set = set()
                    for u in range(len(refs_to_by_value_length[1])):
                        i = find_key_index(ncap, refs_to_by_value_length[1][u])
                        current_node_caption = ncap[i]
                        if (current_node_caption not in already_covered_set):
                            current_node_vals = nvals[i]
                            referred_caption = list(list(refs_to.values())[i].keys())[0]
                            referred_val = list(list(refs_to.values())[i].values())[0]
                            if key_exists(refs_to, referred_caption):
                                if (referred_caption in refs_to_by_value_length[1]):
                                    if key_exists(refs_to[referred_caption], current_node_caption):
                                        ref_val_other = refs_to[referred_caption][current_node_caption]
                                        if (referred_val == ref_val_other):
                                            subset_node = get_subset_node_info(int_repr, current_node_caption, referred_val)
                                            subset_node2 = get_subset_node_info(int_repr, referred_caption, referred_val)
                                            int_repr = transform_case_1_4(subset_node, subset_node2, int_repr, referred_val, idr)
                                            idr += 1
                                            del_ref(refs_to, current_node_caption)
                                            del_ref(refs_to, referred_caption)
                                            already_covered_set.add(referred_caption)
                                            if key_exists(warning, current_node_caption):
                                                del_ref(warning, current_node_caption)
                                            if key_exists(warning, referred_caption):
                                                del_ref(warning, referred_caption)
                                        else:
                                            subset_node = get_subset_node_info(int_repr, current_node_caption, referred_val)
                                            int_repr = transform_case_1_1(subset_node, int_repr, referred_caption, referred_val, idr)
                                            idr += 1
                                            subset_node2 = get_subset_node_info(int_repr, referred_caption, ref_val_other)
                                            int_repr = transform_case_1_1(subset_node2, int_repr, current_node_caption, ref_val_other, idr)
                                            idr += 1
                                            del refs_to[current_node_caption]
                                            del refs_to[referred_caption]
                                            already_covered_set.add(referred_caption)
                                            if key_exists(warning, current_node_caption):
                                                del warning[current_node_caption]
                                            if key_exists(warning, referred_caption):
                                                del warning[referred_caption]
                                    else:
                                        subset_node = get_subset_node_info(int_repr, current_node_caption, referred_val)
                                        int_repr = transform_case_1_1(subset_node, int_repr, referred_caption, referred_val, idr)
                                        idr += 1
                                        second_node_caption = referred_caption
                                        second_referred_caption = list(refs_to[referred_caption].keys())[0]
                                        second_referred_val = list(refs_to[referred_caption].values())[0]
                                        subset_node2 = get_subset_node_info(int_repr, second_node_caption, second_referred_val)
                                        int_repr = transform_case_1_1(subset_node2, int_repr, second_referred_caption, second_referred_val, idr)
                                        idr += 1
                                        del refs_to[current_node_caption]
                                        del refs_to[referred_caption]
                                        already_covered_set.add(referred_caption)
                                        if key_exists(warning, current_node_caption):
                                            del warning[current_node_caption]
                                        if key_exists(warning, referred_caption):
                                            del warning[referred_caption]
                                else:
                                    if key_does_not_exist(warning, current_node_caption):
                                        warning[current_node_caption] = current_node_vals
                            else:
                                if key_exists(referred_by_i, current_node_caption):
                                    check_size(referred_by_i[current_node_caption], current_node_caption)
                                    if key_exists(refs_to_i, current_node_caption):
                                        check_size(refs_to_i[current_node_caption], current_node_caption)
                                        int_repr = transform_case_3_1(referred_by_i, current_node_caption, int_repr, referred_caption, referred_val, idr)
                                        idr += 1
                                        del refs_to[current_node_caption]
                                        del refs_to_i[current_node_caption]
                                        del referred_by_i[current_node_caption]
                                    else:
                                        int_repr = transform_case_3_1(referred_by_i, current_node_caption, int_repr, referred_caption, referred_val, idr)
                                        idr += 1
                                        del refs_to[current_node_caption]
                                        del referred_by_i[current_node_caption]
                                else:
                                    subset_node = get_subset_node_info(int_repr, current_node_caption, referred_val)
                                    int_repr = transform_case_1_1(subset_node, int_repr, referred_caption, referred_val, idr)
                                    idr += 1
                                    del refs_to[current_node_caption]
                                    if key_exists(warning, current_node_caption):
                                        del warning[current_node_caption]
                else:
                    if key_does_not_exist(warning, current_node_caption):
                        warning[current_node_caption] = current_node_vals
    
    enrich_relationships_with_predicate_metadata(int_repr, json_object)

    # Remove dangling references
    node_ids = {n['id'] for n in int_repr['nodes']}
    int_repr['relationships'] = [
        rel for rel in int_repr['relationships']
        if rel['fromId'] in node_ids and rel['toId'] in node_ids
    ]
    
    if return_visual:
        return get_visualization(int_repr)
    else:
        return int_repr
