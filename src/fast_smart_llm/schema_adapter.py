"""Schema adapter for FastSmartLLM: converts Pydantic models to Gemini and OpenAI strict formats.
Resolves $defs and $ref, ensures additionalProperties: false, and handles nullability.
"""
import copy
from typing import Any, Optional, Set, Type, Union
from pydantic import BaseModel


def inline_schema_defs(schema: dict) -> dict:
    """Recursively inlines all $ref pointers from $defs or definitions and strips definition blocks.

    This ensures schemas are compatible with APIs like Gemini v1beta which reject $ref / $defs.
    """
    resolved = copy.deepcopy(schema)
    defs = {**resolved.get("definitions", {}), **resolved.get("$defs", {})}

    def _resolve_node(node: Any, seen: Set[str]) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                ref_str = node["$ref"]
                ref_key = ref_str.split("/")[-1]
                if ref_key in defs:
                    if ref_str in seen:
                        # Prevent infinite recursion on recursive models
                        return {
                            "type": "object",
                            "description": f"Recursive reference to {ref_key}",
                        }
                    target = copy.deepcopy(defs[ref_key])
                    resolved_target = _resolve_node(target, seen | {ref_str})
                    for k, v in node.items():
                        if k != "$ref":
                            resolved_target[k] = _resolve_node(v, seen)
                    return resolved_target
                return node
            return {k: _resolve_node(v, seen) for k, v in node.items()}
        elif isinstance(node, list):
            return [_resolve_node(item, seen) for item in node]
        return node

    result = _resolve_node(resolved, set())
    if isinstance(result, dict):
        result.pop("$defs", None)
        result.pop("definitions", None)
    return result


def _clean_for_gemini(node: Any) -> Any:
    """Recursively transforms schema into Gemini OpenAPI compatible format."""
    if isinstance(node, dict):
        # 1. Handle anyOf: convert single-type nullable anyOf into nullable: True, keep multi-type anyOf
        if "anyOf" in node:
            branches = node["anyOf"]
            non_null = [
                b for b in branches if isinstance(b, dict) and b.get("type") != "null"
            ]
            has_null = any(
                isinstance(b, dict) and b.get("type") == "null" for b in branches
            )
            if len(non_null) == 1:
                base = copy.deepcopy(non_null[0])
                if has_null:
                    base["nullable"] = True
                if "description" in node and "description" not in base:
                    base["description"] = node["description"]
                cleaned = _clean_for_gemini(base)
            elif len(non_null) > 1:
                cleaned = {"anyOf": [_clean_for_gemini(b) for b in non_null]}
                if has_null:
                    cleaned["nullable"] = True
                if "description" in node:
                    cleaned["description"] = node["description"]
            else:
                cleaned = {"type": "string", "nullable": True}
                if "description" in node:
                    cleaned["description"] = node["description"]
        else:
            cleaned = copy.deepcopy(node)

        # 2. Handle type as list e.g. ["string", "null"] or ["string", "number"]
        if "type" in cleaned and isinstance(cleaned["type"], list):
            types = cleaned["type"]
            non_null_types = [t for t in types if t != "null"]
            has_null = "null" in types
            if len(non_null_types) == 1:
                cleaned["type"] = non_null_types[0]
                if has_null:
                    cleaned["nullable"] = True
            elif len(non_null_types) > 1:
                del cleaned["type"]
                cleaned["anyOf"] = [{"type": t} for t in non_null_types]
                if has_null:
                    cleaned["nullable"] = True
            else:
                cleaned["type"] = "string"
                cleaned["nullable"] = True

        # 3. Strip keywords rejected by Gemini v1beta responseSchema
        for key in (
            "title",
            "$schema",
            "$id",
            "$comment",
            "default",
            "additionalProperties",
            "$defs",
            "definitions",
            "minLength",
            "maxLength",
            "minimum",
            "maximum",
            "exclusiveMinimum",
            "exclusiveMaximum",
            "multipleOf",
            "uniqueItems",
            "minProperties",
            "maxProperties",
            "patternProperties",
            "const",
            "examples",
            "prefixItems",
        ):
            cleaned.pop(key, None)

        if "pattern" in cleaned:
            pat = cleaned.pop("pattern")
            if "description" in cleaned:
                if f"format: {pat}" not in cleaned["description"]:
                    cleaned["description"] += f" (format: {pat})"
            else:
                cleaned["description"] = f"Format: {pat}"

        # 4. Recursively clean remaining fields
        for k, v in list(cleaned.items()):
            if k == "properties" and isinstance(v, dict):
                cleaned[k] = {
                    prop_name: _clean_for_gemini(prop_val)
                    for prop_name, prop_val in v.items()
                }
            elif k == "items":
                cleaned[k] = _clean_for_gemini(v)
            elif isinstance(v, dict):
                cleaned[k] = _clean_for_gemini(v)
            elif isinstance(v, list) and k not in ("required", "enum"):
                cleaned[k] = [_clean_for_gemini(item) for item in v]

        # 5. Gemini OpenAPI compliance: type object must have properties map without injecting fake fields
        if cleaned.get("type") == "object" and "properties" not in cleaned:
            cleaned["properties"] = {}

        return cleaned
    elif isinstance(node, list):
        return [_clean_for_gemini(item) for item in node]
    return node


def to_gemini_response_schema(
    pydantic_model: Union[Type[BaseModel], BaseModel, dict],
) -> dict:
    """Converts a Pydantic model class, instance, or JSON schema to Gemini v1beta responseSchema format.

    Inlines all $defs, strips titles, removes additionalProperties, and translates anyOf nullables.
    """
    if isinstance(pydantic_model, type) and issubclass(pydantic_model, BaseModel):
        raw_schema = pydantic_model.model_json_schema()
    elif isinstance(pydantic_model, BaseModel):
        raw_schema = pydantic_model.__class__.model_json_schema()
    elif isinstance(pydantic_model, dict):
        raw_schema = pydantic_model
    else:
        raise TypeError(
            f"Expected BaseModel subclass, instance, or dict, got {type(pydantic_model)}"
        )

    inlined = inline_schema_defs(raw_schema)
    return _clean_for_gemini(inlined)


def _normalize_for_openai_strict(node: Any) -> Any:
    """Recursively normalizes schema for OpenAI Strict Mode (Structured Outputs RFC)."""
    if isinstance(node, dict):
        res = copy.deepcopy(node)
        is_nullable = bool(res.pop("nullable", False))
        # Remove unsupported keywords in strict mode
        for key in (
            "default",
            "$schema",
            "$defs",
            "definitions",
            "minLength",
            "maxLength",
            "minimum",
            "maximum",
            "exclusiveMinimum",
            "exclusiveMaximum",
            "multipleOf",
            "minItems",
            "maxItems",
            "uniqueItems",
            "minProperties",
            "maxProperties",
            "patternProperties",
            "const",
            "examples",
        ):
            res.pop(key, None)

        if "pattern" in res:
            pat = res.pop("pattern")
            if "description" in res:
                if f"format: {pat}" not in res["description"]:
                    res["description"] += f" (format: {pat})"
            else:
                res["description"] = f"Format: {pat}"

        if res.get("type") == "object" or "properties" in res:
            res["type"] = "object"
            res["additionalProperties"] = False
            props = res.get("properties", {})
            orig_required = set(res.get("required", []))
            normalized_props = {}

            for prop_name, prop_schema in props.items():
                norm_prop = _normalize_for_openai_strict(prop_schema)
                # If not in original required, wrap with anyOf nullable
                if prop_name not in orig_required:
                    is_already_nullable = False
                    if "anyOf" in norm_prop:
                        is_already_nullable = any(
                            b.get("type") == "null"
                            for b in norm_prop["anyOf"]
                            if isinstance(b, dict)
                        )
                    if not is_already_nullable:
                        norm_prop = {"anyOf": [norm_prop, {"type": "null"}]}
                normalized_props[prop_name] = norm_prop

            res["properties"] = normalized_props
            # Strict mode invariant: all defined properties MUST be in required
            res["required"] = list(normalized_props.keys())

        if "items" in res:
            res["items"] = _normalize_for_openai_strict(res["items"])
        if "prefixItems" in res:
            prefix_items = res["prefixItems"]
            if isinstance(prefix_items, list):
                res["prefixItems"] = [
                    _normalize_for_openai_strict(it) for it in prefix_items
                ]
            else:
                res["prefixItems"] = _normalize_for_openai_strict(prefix_items)
        if "anyOf" in res:
            res["anyOf"] = [_normalize_for_openai_strict(b) for b in res["anyOf"]]
        if "oneOf" in res:
            res["oneOf"] = [_normalize_for_openai_strict(b) for b in res["oneOf"]]
        if "allOf" in res:
            res["allOf"] = [_normalize_for_openai_strict(b) for b in res["allOf"]]

        if is_nullable:
            if "anyOf" in res:
                has_null_branch = any(
                    isinstance(b, dict) and b.get("type") == "null"
                    for b in res["anyOf"]
                )
                if not has_null_branch:
                    res["anyOf"].append({"type": "null"})
            elif res.get("type") != "null":
                res = {"anyOf": [res, {"type": "null"}]}

        return res
    elif isinstance(node, list):
        return [_normalize_for_openai_strict(item) for item in node]
    return node


def to_openai_strict_schema(
    pydantic_model: Union[Type[BaseModel], BaseModel, dict],
) -> dict:
    """Converts a Pydantic model class, instance, or JSON schema to OpenAI Strict Structured Outputs format.

    Inlines $defs, enforces additionalProperties: false, puts all fields in required,
    and wraps optional fields in anyOf with null.
    """
    if isinstance(pydantic_model, type) and issubclass(pydantic_model, BaseModel):
        raw_schema = pydantic_model.model_json_schema()
    elif isinstance(pydantic_model, BaseModel):
        raw_schema = pydantic_model.__class__.model_json_schema()
    elif isinstance(pydantic_model, dict):
        raw_schema = pydantic_model
    else:
        raise TypeError(
            f"Expected BaseModel subclass, instance, or dict, got {type(pydantic_model)}"
        )

    inlined = inline_schema_defs(raw_schema)
    return _normalize_for_openai_strict(inlined)


def _clean_for_gemini_tool(node: Any) -> Any:
    """Recursively transforms schema into Gemini OpenAPI Function Calling compatible format.

    Inlines $defs, translates anyOf nullables to nullable: True, strips unsupported keywords,
    and preserves descriptions, enums, properties, items, and required fields.
    For type: object with no properties, ensures properties: {} without injecting fake fields.
    """
    if isinstance(node, dict):
        # 1. Handle anyOf: convert single-type nullable anyOf into nullable: True, keep multi-type anyOf
        if "anyOf" in node:
            branches = node["anyOf"]
            non_null = [
                b for b in branches if isinstance(b, dict) and b.get("type") != "null"
            ]
            has_null = any(
                isinstance(b, dict) and b.get("type") == "null" for b in branches
            )
            if len(non_null) == 1:
                base = copy.deepcopy(non_null[0])
                if has_null:
                    base["nullable"] = True
                if "description" in node and "description" not in base:
                    base["description"] = node["description"]
                cleaned = _clean_for_gemini_tool(base)
            elif len(non_null) > 1:
                cleaned = {"anyOf": [_clean_for_gemini_tool(b) for b in non_null]}
                if has_null:
                    cleaned["nullable"] = True
                if "description" in node:
                    cleaned["description"] = node["description"]
            else:
                cleaned = {"type": "string", "nullable": True}
                if "description" in node:
                    cleaned["description"] = node["description"]
        else:
            cleaned = copy.deepcopy(node)

        # 2. Handle type as list e.g. ["string", "null"] or ["string", "number"]
        if "type" in cleaned and isinstance(cleaned["type"], list):
            types = cleaned["type"]
            non_null_types = [t for t in types if t != "null"]
            has_null = "null" in types
            if len(non_null_types) == 1:
                cleaned["type"] = non_null_types[0]
                if has_null:
                    cleaned["nullable"] = True
            elif len(non_null_types) > 1:
                del cleaned["type"]
                cleaned["anyOf"] = [{"type": t} for t in non_null_types]
                if has_null:
                    cleaned["nullable"] = True
            else:
                cleaned["type"] = "string"
                cleaned["nullable"] = True

        # 3. Strip keywords rejected by Gemini OpenAPI Function Calling
        for key in (
            "title",
            "$schema",
            "default",
            "additionalProperties",
            "$defs",
            "definitions",
            "minLength",
            "maxLength",
            "minimum",
            "maximum",
            "exclusiveMinimum",
            "exclusiveMaximum",
            "multipleOf",
            "uniqueItems",
            "const",
            "examples",
            "prefixItems",
        ):
            cleaned.pop(key, None)

        if "pattern" in cleaned:
            pat = cleaned.pop("pattern")
            if "description" in cleaned:
                if f"format: {pat}" not in cleaned["description"]:
                    cleaned["description"] += f" (format: {pat})"
            else:
                cleaned["description"] = f"Format: {pat}"

        # 4. Recursively clean remaining fields
        for k, v in list(cleaned.items()):
            if k == "properties" and isinstance(v, dict):
                cleaned[k] = {
                    prop_name: _clean_for_gemini_tool(prop_val)
                    for prop_name, prop_val in v.items()
                }
            elif k == "items":
                cleaned[k] = _clean_for_gemini_tool(v)
            elif isinstance(v, dict):
                cleaned[k] = _clean_for_gemini_tool(v)
            elif isinstance(v, list) and k not in ("required", "enum"):
                cleaned[k] = [_clean_for_gemini_tool(item) for item in v]

        # 5. Gemini OpenAPI Function Calling compliance: type object must have properties map
        if cleaned.get("type") == "object" and "properties" not in cleaned:
            cleaned["properties"] = {}

        # 6. Ensure every property or leaf node has a valid type if it doesn't specify anyOf
        if "type" not in cleaned and "anyOf" not in cleaned:
            cleaned["type"] = "string"
        elif cleaned.get("type") == "null":
            cleaned["type"] = "string"
            cleaned["nullable"] = True

        return cleaned
    elif isinstance(node, list):
        return [_clean_for_gemini_tool(item) for item in node]
    return node


def to_gemini_tool_schema(
    pydantic_model: Optional[Union[Type[BaseModel], BaseModel, dict]],
) -> dict:
    """Converts a Pydantic model class, instance, or JSON schema to Gemini v1beta FunctionDeclaration parameter format.

    Inlines all $defs, strips titles, removes additionalProperties and defaults,
    translates anyOf nullables, preserves field descriptions and required fields,
    and ensures parameterless tools produce {'type': 'object', 'properties': {}}.
    """
    if pydantic_model is None:
        return {"type": "object", "properties": {}}

    if isinstance(pydantic_model, type) and issubclass(pydantic_model, BaseModel):
        raw_schema = pydantic_model.model_json_schema()
    elif isinstance(pydantic_model, BaseModel):
        raw_schema = pydantic_model.__class__.model_json_schema()
    elif isinstance(pydantic_model, dict):
        raw_schema = pydantic_model
    else:
        raise TypeError(
            f"Expected BaseModel subclass, instance, or dict, got {type(pydantic_model)}"
        )

    inlined = inline_schema_defs(raw_schema)
    return _clean_for_gemini_tool(inlined)
