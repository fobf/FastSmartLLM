"""Optional telemetry adapters for FastSmartLLM."""
from .otel import create_otel_hooks

__all__ = ["create_otel_hooks"]
