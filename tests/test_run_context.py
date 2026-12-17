"""Adversarial Red-Green TDD tests for RunContext[Deps] in tools.py."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Annotated, Optional
import pytest

from fast_smart_llm.tools import (
    FastSmartToolRegistry,
    RunContext,
    RunContext as RC,
    ToolTier,
    tool,
)


@dataclass
class FakeDB:
    prefix: str


def test_run_context_excluded_from_schema_and_docstring():
    @tool(tier=ToolTier.PROBE)
    def lookup_user(ctx: RunContext[FakeDB], user_id: str) -> str:
        """Look up a user by ID.

        Args:
            ctx: Internal database context (must not leak).
            user_id: Target user identifier.
        """
        return f"{ctx.deps.prefix}:{user_id}"

    @tool(tier=ToolTier.PROBE)
    def lookup_user_plain(user_id: str) -> str:
        """Look up a user by ID.

        Args:
            user_id: Target user identifier.
        """
        return user_id

    reg_with_ctx = FastSmartToolRegistry(deps=FakeDB(prefix="prod"))
    reg_with_ctx.register(lookup_user)

    reg_plain = FastSmartToolRegistry()
    reg_plain.register(lookup_user_plain)

    prefix_ctx = reg_with_ctx.export_frozen_prefix().replace("lookup_user", "X")
    prefix_plain = reg_plain.export_frozen_prefix().replace("lookup_user_plain", "X")
    assert prefix_ctx == prefix_plain
    assert "Internal database context" not in reg_with_ctx.export_frozen_prefix()
    assert (
        "ctx"
        not in reg_with_ctx.to_gemini_declarations()[0]["parameters"]["properties"]
    )

    result = reg_with_ctx.execute("lookup_user", user_id="u42")
    assert result == "prod:u42"


def test_run_context_pep563_local_type_alias_and_annotated():
    @dataclass
    class LocalDeps:
        tag: str

    @tool
    def with_local_and_alias(
        ctx: Annotated[RC[LocalDeps], "injected"],
        query: str,
    ) -> str:
        return f"{ctx.deps.tag}:{query}:{ctx.call_id}:{ctx.attempt}"

    reg = FastSmartToolRegistry(deps=LocalDeps(tag="local"))
    reg.register(with_local_and_alias)
    assert "ctx" not in reg.to_openai_tools()[0]["function"]["parameters"]["properties"]
    out = reg.execute_with_context(
        "with_local_and_alias", call_id="c-1", attempt=2, query="hello"
    )
    assert out == "local:hello:c-1:2"


def test_run_context_duplicate_raises_type_error():
    with pytest.raises(TypeError, match="multiple RunContext"):

        @tool
        def bad_tool(a: RunContext[FakeDB], b: RunContext[FakeDB], x: int) -> int:
            return x


def test_run_context_unset_vs_explicit_none():
    @tool
    def nullable_deps(ctx: RunContext[Optional[FakeDB]], x: str) -> str:
        return f"{ctx.deps}:{x}"

    reg_unset = FastSmartToolRegistry()
    reg_unset.register(nullable_deps)
    with pytest.raises(ValueError, match="RunContext"):
        reg_unset.execute("nullable_deps", x="test")

    reg_none = FastSmartToolRegistry(deps=None)
    reg_none.register(nullable_deps)
    assert reg_none.execute("nullable_deps", x="test") == "None:test"


@pytest.mark.asyncio
async def test_run_context_parallel_aexecute_isolated_call_ids():
    @tool
    async def async_echo(ctx: RunContext[FakeDB], val: str) -> tuple[str, str]:
        await asyncio.sleep(0.005)
        return ctx.deps.prefix, f"{ctx.call_id}:{val}"

    reg = FastSmartToolRegistry(deps=FakeDB(prefix="db"))
    reg.register(async_echo)

    r1, r2 = await asyncio.gather(
        reg.aexecute_with_context("async_echo", call_id="c1", val="one"),
        reg.aexecute_with_context("async_echo", call_id="c2", val="two"),
    )
    assert r1 == ("db", "c1:one")
    assert r2 == ("db", "c2:two")
