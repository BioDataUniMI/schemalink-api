"""LinkML validation, and conversion between schema formats."""
import logging
from typing import Any, Dict

import yaml
from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import FileResponse, JSONResponse
from linkml.generators.pydanticgen import PydanticGenerator
from linkml_runtime.linkml_model.meta import SchemaDefinition
from pydantic import BaseModel, Field

from export_algorithm import convert_internal_representation_to_yaml, dump_yaml_schema
from linkml_translator import translate_linkml_oo
from pgschema import convert_internal_representation_to_pgschema_dict, dump_pgschema, translate_pgschema

router = APIRouter()


class LinkMLOOTranslateRequest(BaseModel):
    yaml_content: str = Field(..., description="Object-Oriented LinkML YAML schema content")
    return_visual: bool = Field(default=True, description="If True, return visual representation; if False, return internal representation")


class JSONExportRequest(BaseModel):
    graph_json: Dict[str, Any] = Field(..., description="Internal representation JSON graph with nodes, relationships, and metadata")


class PGSchemaTranslateRequest(BaseModel):
    pgschema_content: str = Field(..., description="PG-Schema text content")


class PGSchemaExportRequest(BaseModel):
    graph_json: Dict[str, Any] = Field(..., description="Internal representation JSON graph with nodes, relationships, and metadata")


@router.post(
    "/api/gen-pydantic/",
    openapi_extra={
        "requestBody": {
            "content": {"application/x-yaml"},
            "required": True,
        },
    },
)
async def gen_pydantic(request: Request):
    raw_body = await request.body()
    try:
        data = yaml.safe_load(raw_body)
    except yaml.YAMLError:
        raise HTTPException(status_code=422, detail="Invalid YAML")

    try:
        schema = SchemaDefinition(**data)
    except Exception as e:
        raise HTTPException(status_code=422, detail=str(e))

    generator = PydanticGenerator(schema=schema)
    pydantic_model = generator.serialize()

    with open("pydantic_model.py", "w") as f:
        f.write(pydantic_model)

    return FileResponse(
        "pydantic_model.py",
        media_type="application/octet-stream",
        filename="pydantic_model.py",
    )


@router.post(
    "/api/validate-linkml/",
    openapi_extra={
        "requestBody": {
            "content": {"application/x-yaml"},
            "required": True,
        },
    },
)

async def validate_linkml(request: Request):
    raw_body = await request.body()
    try:
        data = yaml.safe_load(raw_body)
    except yaml.YAMLError:
        raise HTTPException(status_code=422, detail="Invalid YAML")

    '''
    with open("schema.yaml", "w") as f:
        f.write(yaml.dump(data))

    problems = Linter.validate_schema("schema.yaml")

    with open("report.json", "w") as f:
        formatter = JsonFormatter(f)
        formatter.start_report()
        for problem in problems:
            formatter.handle_problem(problem)
        formatter.end_report()

        return FileResponse(
            "report.json", media_type="application/json", filename="report.json"
        )
    '''


@router.post("/api/linkml/oo/translate/")
async def translate_linkml_oo_schema(request: LinkMLOOTranslateRequest):
    """
    POST /api/linkml/oo/translate/ - Translate Object-Oriented LinkML YAML schema to visual representation JSON

    This endpoint takes an Object-Oriented LinkML YAML schema and converts it into a visual representation
    format with nodes and relationships suitable for diagram visualization.

    This translator specifically handles OO LinkML patterns where classes have attributes that reference
    other classes. For other LinkML patterns, use appropriate endpoints.

    Args:
        request: LinkMLOOTranslateRequest containing:
            - yaml_content: Object-Oriented LinkML YAML schema as string
            - return_visual: If True (default), return visual representation; if False, return internal representation

    Returns:
        JSONResponse containing the transformed representation with nodes and relationships
    """
    try:
        # Validate YAML content
        if not request.yaml_content or not request.yaml_content.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="YAML content cannot be empty"
            )

        # Translate OO LinkML to visual representation
        result = translate_linkml_oo(request.yaml_content, return_visual=request.return_visual)
        print("Translation result:", result)
        return JSONResponse(content=result, status_code=200)

    except yaml.YAMLError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid YAML format: {str(e)}"
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid OO LinkML schema: {str(e)}"
        )
    except Exception as e:
        logging.error(f"Error translating OO LinkML schema: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {str(e)}"
        )


@router.post("/api/export/json-to-yaml/")
async def export_json_to_yaml(request: JSONExportRequest):
    """
    POST /api/export/json-to-yaml/ - Convert internal representation JSON to LinkML YAML schema

    This endpoint takes an internal representation JSON graph (with nodes, relationships, and metadata)
    and converts it into a LinkML YAML schema using the export algorithm.

    Args:
        request: JSONExportRequest containing:
            - graph_json: Internal representation JSON graph with nodes, relationships, and metadata

    Returns:
        JSONResponse containing the YAML schema as a string
    """
    try:
        # Validate required fields
        if "nodes" not in request.graph_json:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Graph JSON must contain 'nodes' field"
            )
        if "relationships" not in request.graph_json:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Graph JSON must contain 'relationships' field"
            )

        # Convert JSON to YAML using the export algorithm (clean implementation)
        yaml_schema = convert_internal_representation_to_yaml(request.graph_json)

        # Convert YAML schema dict to YAML string
        yaml_string = dump_yaml_schema(yaml_schema)

        return JSONResponse(
            content={"yaml_content": yaml_string, "yaml_schema": yaml_schema},
            status_code=200
        )

    except KeyError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Missing required field in graph JSON: {str(e)}"
        )
    except Exception as e:
        logging.error(f"Error converting JSON to YAML: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {str(e)}"
        )


@router.post("/api/pgschema/translate/")
async def translate_pgschema_schema(request: PGSchemaTranslateRequest):
    """
    POST /api/pgschema/translate/ - Translate PG-Schema text to visual representation JSON

    This endpoint takes a PG-Schema text schema and converts it into a visual representation
    format with nodes and relationships suitable for diagram visualization.

    Args:
        request: PGSchemaTranslateRequest containing:
            - pgschema_content: PG-Schema text content

    Returns:
        JSONResponse containing the transformed representation with nodes and relationships
    """
    try:
        if not request.pgschema_content or not request.pgschema_content.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="PG-Schema content cannot be empty"
            )

        result = translate_pgschema(request.pgschema_content)
        return JSONResponse(content=result, status_code=200)

    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid PG-Schema: {str(e)}"
        )
    except Exception as e:
        logging.error(f"Error translating PG-Schema: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {str(e)}"
        )


@router.post("/api/export/json-to-pgschema/")
async def export_json_to_pgschema(request: PGSchemaExportRequest):
    """
    POST /api/export/json-to-pgschema/ - Convert internal representation JSON to PG-Schema text

    This endpoint takes an internal representation JSON graph (with nodes, relationships, and metadata)
    and converts it into PG-Schema text using the export algorithm.

    Args:
        request: PGSchemaExportRequest containing:
            - graph_json: Internal representation JSON graph with nodes, relationships, and metadata

    Returns:
        JSONResponse containing the PG-Schema text as a string
    """
    try:
        if "nodes" not in request.graph_json:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Graph JSON must contain 'nodes' field"
            )
        if "relationships" not in request.graph_json:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Graph JSON must contain 'relationships' field"
            )

        pgschema_dict = convert_internal_representation_to_pgschema_dict(request.graph_json)
        pgschema_content = dump_pgschema(pgschema_dict)

        return JSONResponse(
            content={"pgschema_content": pgschema_content},
            status_code=200
        )

    except KeyError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Missing required field in graph JSON: {str(e)}"
        )
    except Exception as e:
        logging.error(f"Error converting JSON to PG-Schema: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {str(e)}"
        )
