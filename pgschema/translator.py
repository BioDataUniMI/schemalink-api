"""
PG-Schema (text) -> internal JSON representation of SchemaLink.

Entry point: translate_pgschema(). It mirrors translate_linkml_oo() in linkml_translator.py.
"""

import re
from typing import Any, Dict

from antlr4 import CommonTokenStream, InputStream

from .constraints import (apply_property_constraints, apply_semantic_constraints, extract_constraints,
                          parse_constraints_to_json)
from .grammar.pgsLexer import pgsLexer
from .grammar.pgsParser import pgsParser
from .visitor import PGSchemaToJsonVisitor


def translate_pgschema(pgschema_content: str) -> Dict[str, Any]:
    """
    Translate a PG-Schema to the internal JSON representation (nodes + relationships),
    in the format that translate_linkml_oo produces for LinkML.

    Raise ValueError if the content is empty or has syntax errors.
    """
    if not pgschema_content or not pgschema_content.strip():
        raise ValueError("PG-Schema content cannot be empty")

    raw_text = pgschema_content

    def auto_fix_graph_name(match):
        safe_name = match.group(1).strip().replace(" ", "_")
        return f"CREATE GRAPH TYPE {safe_name} {match.group(2)}"

    # Find "CREATE GRAPH TYPE <anything> STRICT/LOOSE" and apply the function
    raw_text = re.sub(r'(?i)CREATE\s+GRAPH\s+TYPE\s+(.*?)\s+(STRICT|LOOSE)', auto_fix_graph_name, raw_text)

    pattern = r'([a-zA-Z0-9_]+)\s*\\\/\s*([a-zA-Z0-9_]+)'
    replacement = r'\1 | \2 | (\1 & \2)'
    processed_text = re.sub(pattern, replacement, raw_text)

    # cut out the constraints
    clean_code, constraints_str = extract_constraints(processed_text)
    input_stream = InputStream(clean_code)

    lexer = pgsLexer(input_stream)
    stream = CommonTokenStream(lexer)

    parser = pgsParser(stream)
    tree = parser.pgs()

    if parser.getNumberOfSyntaxErrors() > 0:
        raise ValueError("PG-Schema contains syntax errors")

    visitor = PGSchemaToJsonVisitor()
    visitor.visit(tree)

    # add the constraints back
    if constraints_str:
        parsed_constraints = parse_constraints_to_json(constraints_str)
        apply_property_constraints(visitor.json_schema, parsed_constraints, visitor.alias_table)
        apply_semantic_constraints(visitor.json_schema, parsed_constraints)

    return visitor.json_schema
