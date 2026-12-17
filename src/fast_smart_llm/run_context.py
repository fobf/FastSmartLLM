"""Typed RunContext dependency injection and PEP 563 AST parameter resolver."""
from __future__ import annotations

import ast
from dataclasses import dataclass
import inspect
from typing import (
    Annotated,
    Any,
    Callable,
    Generic,
    Optional,
    TypeVar,
    get_args,
    get_origin,
)

_UNSET = object()
TDeps = TypeVar("TDeps")


@dataclass(frozen=True)
class RunContext(Generic[TDeps]):
    """Read-only per-call dependency context injected into @tool functions."""

    deps: TDeps
    call_id: str = ""
    attempt: int = 1


def _resolve_ast_symbol(node: ast.AST, ns: Optional[dict[str, Any]]) -> Any:
    """Resolves an AST Name or Attribute chain against func.__globals__ without eval."""
    if isinstance(node, ast.Name):
        return ns.get(node.id) if ns else None
    if isinstance(node, ast.Attribute):
        base = _resolve_ast_symbol(node.value, ns)
        if base is not None:
            return getattr(base, node.attr, None)
    return None


def _is_run_context_ast(node: ast.AST, ns: Optional[dict[str, Any]]) -> bool:
    """Checks an AST annotation node for RunContext / Annotated[RunContext, ...]."""
    if isinstance(node, ast.Subscript):
        sym = _resolve_ast_symbol(node.value, ns)
        is_annotated = (
            sym is Annotated
            or (isinstance(node.value, ast.Name) and node.value.id == "Annotated")
            or (
                isinstance(node.value, ast.Attribute) and node.value.attr == "Annotated"
            )
        )
        if is_annotated:
            first = (
                node.slice.elts[0]
                if isinstance(node.slice, ast.Tuple) and node.slice.elts
                else node.slice
            )
            return _is_run_context_ast(first, ns)
        if (
            sym is RunContext
            or (isinstance(node.value, ast.Name) and node.value.id == "RunContext")
            or (
                isinstance(node.value, ast.Attribute)
                and node.value.attr == "RunContext"
            )
        ):
            return True
    elif isinstance(node, (ast.Name, ast.Attribute)):
        sym = _resolve_ast_symbol(node, ns)
        if (
            sym is RunContext
            or (isinstance(node, ast.Name) and node.id == "RunContext")
            or (isinstance(node, ast.Attribute) and node.attr == "RunContext")
        ):
            return True
    return False


def _is_run_context_annotation(ann: Any, ns: Optional[dict[str, Any]] = None) -> bool:
    """Checks whether a runtime or PEP 563 string annotation represents RunContext[T]."""
    if ann is RunContext or get_origin(ann) is RunContext:
        return True
    if get_origin(ann) is Annotated:
        args = get_args(ann)
        if args:
            return _is_run_context_annotation(args[0], ns=ns)
    if isinstance(ann, str):
        try:
            tree = ast.parse(ann.strip(), mode="eval")
            return _is_run_context_ast(tree.body, ns)
        except SyntaxError:
            return False
    return False


def _find_run_context_param(func: Callable) -> Optional[str]:
    """Finds at most one RunContext parameter on func; raises TypeError on duplicates."""
    sig = inspect.signature(func)
    ns = dict(getattr(func, "__globals__", {}) or {})
    ns.setdefault("RunContext", RunContext)
    ns.setdefault("Annotated", Annotated)
    ctx_params: list[str] = []
    for p in sig.parameters.values():
        if p.name in ("self", "cls") or p.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        if p.annotation is not inspect.Parameter.empty and _is_run_context_annotation(
            p.annotation, ns=ns
        ):
            ctx_params.append(p.name)
    if len(ctx_params) > 1:
        tool_name = getattr(func, "__name__", "unnamed_tool")
        raise TypeError(
            f"Tool '{tool_name}' cannot declare multiple RunContext parameters: {ctx_params}"
        )
    return ctx_params[0] if ctx_params else None
