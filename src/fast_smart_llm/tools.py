"""Core Tool Engine & Strict Schema for FastSmartLLM.

Provides ToolTier, ToolMetadata, @tool decorator, and FastSmartToolRegistry
with flat schema resolution for Gemini v1beta Function Declarations and OpenAI Strict Tools.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import functools
import inspect
import json
import re
from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Optional,
    Sequence,
    Type,
    TYPE_CHECKING,
    Union,
    overload,
)

if TYPE_CHECKING:
    from .tool_gate import ZeroTokenToolGate

from pydantic import BaseModel, Field, create_model

from .run_context import (
    _UNSET,
    RunContext,
    _find_run_context_param,
)
from .schema_adapter import (
    to_gemini_tool_schema,
    to_openai_strict_schema,
)


class ToolTier(str, Enum):
    """Categorization of tool capabilities for phased agent execution.

    PROBE: Read-only, inspection, query, and navigation operations. Zero state mutation.
    ACTION: State-modifying, file-writing, remote-executing, or generative operations.
    """

    PROBE = "PROBE"
    ACTION = "ACTION"

    @classmethod
    def _missing_(cls, value: object) -> Optional[ToolTier]:
        if isinstance(value, str):
            val_upper = value.upper()
            for member in cls:
                if member.name == val_upper or member.value == val_upper:
                    return member
        return None


@dataclass
class ToolMetadata:
    """Metadata describing a registered tool."""

    name: str
    description: str
    tier: ToolTier = ToolTier.ACTION
    is_stateful: bool = False
    schema_model: Optional[Type[BaseModel]] = None
    context_param: Optional[str] = None

    def __post_init__(self) -> None:
        if isinstance(self.tier, str) and not isinstance(self.tier, ToolTier):
            self.tier = ToolTier(self.tier)


def _parse_docstring(doc: Optional[str]) -> tuple[str, dict[str, str]]:
    """Extracts high-level tool description and parameter descriptions from docstrings.

    Supports both Google-style (Args: / Parameters:) and Sphinx-style (:param x:).
    """
    if not doc:
        return "", {}

    cleaned = inspect.cleandoc(doc)
    lines = cleaned.split("\n")

    desc_lines: list[str] = []
    param_docs: dict[str, str] = {}

    in_args = False
    current_param: Optional[str] = None
    current_param_desc: list[str] = []

    for line in lines:
        stripped = line.strip()

        # Sphinx style: :param name: description
        sphinx_match = re.match(
            r"^:param\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*:\s*(.*)$", stripped
        )
        if sphinx_match:
            if current_param:
                param_docs[current_param] = " ".join(current_param_desc).strip()
            current_param = sphinx_match.group(1)
            current_param_desc = [sphinx_match.group(2)]
            continue

        # Google style section header: Args:, Arguments:, Parameters:
        if stripped.lower() in ("args:", "arguments:", "parameters:"):
            in_args = True
            if current_param:
                param_docs[current_param] = " ".join(current_param_desc).strip()
                current_param = None
                current_param_desc = []
            continue

        if in_args:
            # Check for new param: 'param_name (type): desc' or 'param_name: desc'
            m = re.match(
                r"^\s*([a-zA-Z_][a-zA-Z0-9_]*)(?:\s*\([^)]*\))?\s*:\s*(.*)$", line
            )
            if m:
                if current_param:
                    param_docs[current_param] = " ".join(current_param_desc).strip()
                current_param = m.group(1)
                current_param_desc = [m.group(2)]
            elif current_param and (line.startswith("    ") or line.startswith("\t")):
                current_param_desc.append(stripped)
            elif stripped == "":
                continue
            else:
                in_args = False
                if current_param:
                    param_docs[current_param] = " ".join(current_param_desc).strip()
                    current_param = None
        else:
            if not stripped.startswith(":param"):
                desc_lines.append(line)

    if current_param:
        param_docs[current_param] = " ".join(current_param_desc).strip()

    return "\n".join(desc_lines).strip(), param_docs


def _build_pydantic_schema_from_func(
    func: Callable,
    name: str,
    param_docs: dict[str, str],
    exclude_param: Optional[str] = None,
) -> Optional[Type[BaseModel]]:
    """Builds a Pydantic BaseModel for parameters from a typed Python function."""
    sig = inspect.signature(func)
    params = [
        p
        for p in sig.parameters.values()
        if p.name not in ("self", "cls")
        and p.name != exclude_param
        and p.kind
        not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]

    if not params:
        return None

    # Check if single parameter is already a BaseModel subclass
    if (
        len(params) == 1
        and inspect.isclass(params[0].annotation)
        and issubclass(params[0].annotation, BaseModel)
    ):
        return params[0].annotation

    fields: dict[str, Any] = {}
    for p in params:
        ann = p.annotation if p.annotation != inspect.Parameter.empty else Any
        default = p.default if p.default != inspect.Parameter.empty else ...
        desc = param_docs.get(p.name)

        if desc:
            field_info = (
                Field(default=default, description=desc)
                if default != ...
                else Field(..., description=desc)
            )
        else:
            field_info = Field(default=default) if default != ... else Field(...)

        fields[p.name] = (ann, field_info)

    model_name = f"{name.title().replace('_', '')}Schema"
    return create_model(model_name, **fields)


def _call_tool_func(
    func: Callable,
    schema_model: Optional[Type[BaseModel]],
    kwargs: Dict[str, Any],
    context_param: Optional[str] = None,
    run_context: Optional[RunContext[Any]] = None,
) -> Any:
    """Executes a tool function adapting kwargs and performing Pydantic validation."""
    if context_param is not None and run_context is None:
        raise ValueError(
            f"Tool '{getattr(func, '__name__', 'tool')}' requires RunContext (deps not provided)."
        )

    sig = inspect.signature(func)
    params = [
        p
        for p in sig.parameters.values()
        if p.name not in ("self", "cls")
        and p.name != context_param
        and p.kind
        not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]
    ctx_kwargs = {context_param: run_context} if context_param is not None else {}

    # Handle parameterless functions
    if not params and not any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    ):
        return func(**ctx_kwargs)

    # Handle single parameter expecting a BaseModel
    if len(params) == 1:
        p = params[0]
        if inspect.isclass(p.annotation) and issubclass(p.annotation, BaseModel):
            if p.name in kwargs and isinstance(kwargs[p.name], p.annotation):
                arg_val = kwargs[p.name]
            elif p.name in kwargs and isinstance(kwargs[p.name], dict):
                arg_val = p.annotation(**kwargs[p.name])
            else:
                arg_val = p.annotation(**kwargs)
            return func(**{**ctx_kwargs, p.name: arg_val})
        elif (
            schema_model is not None
            and inspect.isclass(schema_model)
            and issubclass(schema_model, BaseModel)
            and (
                len(schema_model.model_fields) > 1
                or p.name not in schema_model.model_fields
            )
        ):
            if p.name in kwargs and isinstance(kwargs[p.name], schema_model):
                arg_val = kwargs[p.name]
            elif p.name in kwargs and isinstance(kwargs[p.name], dict):
                arg_val = schema_model(**kwargs[p.name])
            else:
                arg_val = schema_model(**kwargs)
            return func(**{**ctx_kwargs, p.name: arg_val})

    # Standard parameter unpack with validation (preserving typed nested models)
    if schema_model is not None:
        validated = schema_model(**kwargs)
        validated_kwargs = {k: getattr(validated, k) for k in schema_model.model_fields}
        return func(**{**ctx_kwargs, **validated_kwargs})

    return func(**{**ctx_kwargs, **kwargs})


class Tool:
    """Executable tool wrapper holding metadata and execution logic."""

    def __init__(self, func: Callable, metadata: ToolMetadata):
        self.func = func
        self.metadata = metadata
        functools.update_wrapper(self, func)
        self.__name__ = metadata.name
        self.__doc__ = metadata.description

    @property
    def name(self) -> str:
        return self.metadata.name

    @property
    def description(self) -> str:
        return self.metadata.description

    @property
    def tier(self) -> ToolTier:
        return self.metadata.tier

    @property
    def is_stateful(self) -> bool:
        return self.metadata.is_stateful

    @property
    def schema_model(self) -> Optional[Type[BaseModel]]:
        return self.metadata.schema_model

    def execute(self, **kwargs: Any) -> Any:
        """Executes the tool with parameter validation."""
        return self.execute_with_context(**kwargs)

    def execute_with_context(
        self, _run_context: Optional[RunContext[Any]] = None, **kwargs: Any
    ) -> Any:
        """Executes the tool with parameter validation and optional RunContext."""
        return _call_tool_func(
            self.func,
            self.metadata.schema_model,
            kwargs,
            context_param=self.metadata.context_param,
            run_context=_run_context,
        )

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Direct invocation calls the underlying function."""
        return self.func(*args, **kwargs)

    def __repr__(self) -> str:
        return f"<Tool name='{self.name}' tier={self.tier.value}>"


def _create_tool(
    func: Callable,
    name: Optional[str] = None,
    description: Optional[str] = None,
    tier: Union[ToolTier, str] = ToolTier.ACTION,
    is_stateful: bool = False,
    schema_model: Optional[Type[BaseModel]] = None,
) -> Tool:
    """Internal factory creating a Tool instance from a function."""
    tool_name = name or getattr(func, "__name__", "unnamed_tool")
    doc_desc, param_docs = _parse_docstring(getattr(func, "__doc__", None))
    tool_desc = description or doc_desc or f"Tool: {tool_name}"

    ctx_param = _find_run_context_param(func)
    if ctx_param is not None:
        param_docs.pop(ctx_param, None)

    if schema_model is None:
        schema_model = _build_pydantic_schema_from_func(
            func, tool_name, param_docs, exclude_param=ctx_param
        )

    resolved_tier = ToolTier(tier) if isinstance(tier, str) else tier
    metadata = ToolMetadata(
        name=tool_name,
        description=tool_desc,
        tier=resolved_tier,
        is_stateful=is_stateful,
        schema_model=schema_model,
        context_param=ctx_param,
    )
    return Tool(func=func, metadata=metadata)


@overload
def tool(func: Callable) -> Tool:
    ...


@overload
def tool(
    func: None = None,
    *,
    name: Optional[str] = None,
    description: Optional[str] = None,
    tier: Union[ToolTier, str] = ToolTier.ACTION,
    is_stateful: bool = False,
    schema_model: Optional[Type[BaseModel]] = None,
) -> Callable[[Callable], Tool]:
    ...


def tool(
    func: Optional[Union[Callable, Type[BaseModel]]] = None,
    *,
    name: Optional[str] = None,
    description: Optional[str] = None,
    tier: Union[ToolTier, str] = ToolTier.ACTION,
    is_stateful: bool = False,
    schema_model: Optional[Type[BaseModel]] = None,
) -> Union[Tool, Callable[[Callable], Tool]]:
    """Decorator to define a FastSmartLLM tool.

    Can be used as:
        @tool
        def search(query: str) -> str: ...

        @tool(tier=ToolTier.PROBE, description="Search documents")
        def search(query: str) -> str: ...

        @tool(schema_model=MyModel)
        def search(query: str) -> str: ...

        @tool(MyModel)
        def search(params: MyModel) -> str: ...
    """
    # Case: @tool(MyModel) where positional argument is a Pydantic BaseModel class
    if isinstance(func, type) and issubclass(func, BaseModel):
        resolved_schema = func
        return lambda f: _create_tool(
            f,
            name=name,
            description=description,
            tier=tier,
            is_stateful=is_stateful,
            schema_model=resolved_schema,
        )

    # Case: @tool bare decorator
    if callable(func):
        return _create_tool(
            func,
            name=name,
            description=description,
            tier=tier,
            is_stateful=is_stateful,
            schema_model=schema_model,
        )

    # Case: @tool(...) with keyword arguments
    def decorator(fn: Callable) -> Tool:
        return _create_tool(
            fn,
            name=name,
            description=description,
            tier=tier,
            is_stateful=is_stateful,
            schema_model=schema_model,
        )

    return decorator


class FastSmartToolRegistry:
    """Registry managing FastSmartLLM tools, schema exports, and execution.

    Exports tools to flat Gemini v1beta FunctionDeclaration objects and OpenAI Strict Tools.
    """

    def __init__(
        self,
        tool_gate: Optional[ZeroTokenToolGate] = None,
        deps: Any = _UNSET,
    ) -> None:
        self._tools: dict[str, Tool] = {}
        self.tool_gate = tool_gate
        self.deps = deps

    def register(
        self,
        func_or_tool: Optional[Union[Callable, Tool]] = None,
        *,
        name: Optional[str] = None,
        description: Optional[str] = None,
        tier: Optional[Union[ToolTier, str]] = None,
        is_stateful: Optional[bool] = None,
        schema_model: Optional[Type[BaseModel]] = None,
    ) -> Union[Tool, Callable[[Callable], Tool]]:
        """Registers a function or Tool into the registry.

        Can be called as a method `registry.register(func)` or decorator `@registry.register`.
        """

        def _register_item(item: Union[Callable, Tool]) -> Tool:
            if isinstance(item, Tool):
                target_name = name or item.name
                target_desc = description or item.description
                target_tier = (
                    (ToolTier(tier) if isinstance(tier, str) else tier)
                    if tier is not None
                    else item.tier
                )
                target_stateful = (
                    is_stateful if is_stateful is not None else item.is_stateful
                )
                target_schema = (
                    schema_model if schema_model is not None else item.schema_model
                )
                if (
                    target_name != item.name
                    or target_desc != item.description
                    or target_tier != item.tier
                    or target_stateful != item.is_stateful
                    or target_schema != item.schema_model
                ):
                    item = Tool(
                        func=item.func,
                        metadata=ToolMetadata(
                            name=target_name,
                            description=target_desc,
                            tier=target_tier,
                            is_stateful=target_stateful,
                            schema_model=target_schema,
                        ),
                    )
                self._tools[item.name] = item
                return item
            elif callable(item):
                resolved_tier = (
                    (ToolTier(tier) if isinstance(tier, str) else tier)
                    if tier is not None
                    else ToolTier.ACTION
                )
                resolved_stateful = is_stateful if is_stateful is not None else False
                if hasattr(item, "metadata") and isinstance(
                    item.metadata, ToolMetadata
                ):
                    t = Tool(
                        func=item,
                        metadata=ToolMetadata(
                            name=name or item.metadata.name,
                            description=description or item.metadata.description,
                            tier=(
                                resolved_tier
                                if tier is not None
                                else item.metadata.tier
                            ),
                            is_stateful=(
                                resolved_stateful
                                if is_stateful is not None
                                else item.metadata.is_stateful
                            ),
                            schema_model=(
                                schema_model
                                if schema_model is not None
                                else item.metadata.schema_model
                            ),
                        ),
                    )
                else:
                    t = _create_tool(
                        item,
                        name=name,
                        description=description,
                        tier=resolved_tier,
                        is_stateful=resolved_stateful,
                        schema_model=schema_model,
                    )
                self._tools[t.name] = t
                return t
            else:
                raise TypeError(f"Expected callable or Tool, got {type(item)}")

        if func_or_tool is None:
            return _register_item
        return _register_item(func_or_tool)

    def get_tool(self, name: str) -> Optional[Tool]:
        """Retrieves a registered Tool by name, returning None if not found."""
        return self._tools.get(name)

    def list_tools(self) -> List[Tool]:
        """Returns a list of all registered Tool instances."""
        return list(self._tools.values())

    def _build_run_context(
        self,
        tool_obj: Tool,
        deps: Any = _UNSET,
        call_id: str = "",
        attempt: int = 1,
    ) -> Optional[RunContext[Any]]:
        if tool_obj.metadata.context_param is None:
            return None
        resolved_deps = self.deps if deps is _UNSET else deps
        if resolved_deps is _UNSET:
            raise ValueError(
                f"Tool '{tool_obj.name}' requires RunContext (deps not provided)."
            )
        return RunContext(deps=resolved_deps, call_id=call_id, attempt=attempt)

    def execute(self, tool_name: str, /, **kwargs: Any) -> Any:
        """Executes a registered tool by name with keyword arguments."""
        return self.execute_with_context(tool_name, **kwargs)

    def execute_with_context(
        self,
        tool_name: str,
        /,
        deps: Any = _UNSET,
        call_id: str = "",
        attempt: int = 1,
        **kwargs: Any,
    ) -> Any:
        """Executes a registered tool with explicit RunContext metadata."""
        tool_obj = self.get_tool(tool_name)
        if tool_obj is None:
            raise KeyError(f"Tool '{tool_name}' is not registered.")
        if self.tool_gate is not None:
            self.tool_gate.assert_valid(tool_name, kwargs)
        run_ctx = self._build_run_context(
            tool_obj, deps=deps, call_id=call_id, attempt=attempt
        )
        return tool_obj.execute_with_context(_run_context=run_ctx, **kwargs)

    async def aexecute(self, tool_name: str, /, **kwargs: Any) -> Any:
        """Asynchronously executes a registered tool by name with keyword arguments."""
        return await self.aexecute_with_context(tool_name, **kwargs)

    async def aexecute_with_context(
        self,
        tool_name: str,
        /,
        deps: Any = _UNSET,
        call_id: str = "",
        attempt: int = 1,
        **kwargs: Any,
    ) -> Any:
        """Asynchronously executes a registered tool with explicit RunContext metadata."""
        tool_obj = self.get_tool(tool_name)
        if tool_obj is None:
            raise KeyError(f"Tool '{tool_name}' is not registered.")
        if self.tool_gate is not None:
            self.tool_gate.assert_valid(tool_name, kwargs)
        run_ctx = self._build_run_context(
            tool_obj, deps=deps, call_id=call_id, attempt=attempt
        )
        res = tool_obj.execute_with_context(_run_context=run_ctx, **kwargs)
        if inspect.iscoroutine(res):
            return await res
        return res

    def to_gemini_declarations(self) -> List[Dict[str, Any]]:
        """Export tool specifications to flat Gemini v1beta FunctionDeclaration objects.

        Strictly resolves all $defs and $ref pointers using schema_adapter.inline_schema_defs
        and ensures full compatibility with the Gemini Function Calling OpenAPI subset.
        """
        declarations: list[dict[str, Any]] = []
        for tool_obj in self._tools.values():
            decl = {
                "name": tool_obj.name,
                "description": tool_obj.description,
                "parameters": to_gemini_tool_schema(tool_obj.schema_model),
            }
            declarations.append(decl)
        return declarations

    def to_gemini_tools(self) -> List[Dict[str, Any]]:
        """Export tool specifications to Gemini API top-level tools payload format."""
        return [{"function_declarations": self.to_gemini_declarations()}]

    def to_openai_tools(self) -> List[Dict[str, Any]]:
        """Export tool specifications to OpenAI tools format with strict: true."""
        tools: list[dict[str, Any]] = []
        for tool_obj in self._tools.values():
            if tool_obj.schema_model is not None:
                params = to_openai_strict_schema(tool_obj.schema_model)
            else:
                params = {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                    "required": [],
                }
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool_obj.name,
                        "description": tool_obj.description,
                        "strict": True,
                        "parameters": params,
                    },
                }
            )
        return tools

    def export_frozen_prefix(self) -> str:
        """Exports a deterministic, frozen tool specification string for prefix caching.

        Sorted alphabetically by tool name, resolving schemas deterministically so that
        the resulting prefix is completely static and guarantees Radix Tree cache hits.
        """
        lines = [
            "## AVAILABLE TOOLS",
            "You have access to the following tools:",
        ]
        for name in sorted(self._tools.keys()):
            tool_obj = self._tools[name]
            tier_str = (
                tool_obj.tier.value
                if hasattr(tool_obj.tier, "value")
                else str(tool_obj.tier)
            )
            lines.append(f"\n### Tool: {name} (Tier: {tier_str})")
            lines.append(f"Description: {tool_obj.description}")
            if tool_obj.schema_model is not None:
                schema_dict = to_gemini_tool_schema(tool_obj.schema_model)
                schema_json = json.dumps(
                    schema_dict,
                    sort_keys=True,
                    indent=2,
                )
                lines.append(f"Parameters Schema:\n```json\n{schema_json}\n```")
            else:
                lines.append("Parameters: None (empty arguments object `{}`)")

        lines.append("\n## TOOL CALLING INSTRUCTIONS")
        lines.append(
            "To call a tool, respond with a JSON block in the following format:"
        )
        lines.append('```json\n{"tool": "<tool_name>", "args": {<parameters>}}\n```')
        lines.append(
            "When no further tool calls are required, respond directly with your final answer."
        )
        return "\n".join(lines)

    def filter_by_tier(self, tier: Union[ToolTier, str]) -> FastSmartToolRegistry:
        """Returns a new registry containing only tools matching the specified tier."""
        resolved = ToolTier(tier) if isinstance(tier, str) else tier
        new_reg = FastSmartToolRegistry(tool_gate=self.tool_gate, deps=self.deps)
        for t in self._tools.values():
            if t.tier == resolved:
                new_reg.register(t)
        return new_reg

    def subset(self, tool_names: Sequence[str]) -> FastSmartToolRegistry:
        """Returns a new registry containing only the tools specified by name."""
        name_set = set(tool_names)
        new_reg = FastSmartToolRegistry(tool_gate=self.tool_gate, deps=self.deps)
        for name in name_set:
            if name in self._tools:
                new_reg.register(self._tools[name])
        return new_reg

    def __getitem__(self, name: str) -> Tool:
        tool_obj = self.get_tool(name)
        if tool_obj is None:
            raise KeyError(f"Tool '{name}' is not registered.")
        return tool_obj

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def __iter__(self) -> Iterator[Tool]:
        return iter(self._tools.values())
