"""The few Hermes internals the advisor reads, behind one module so a Hermes update that moves
them shows up as a failing contract test instead of a silent behaviour change.

All accessors fail soft: they return ``None`` / ``""`` and the advisor falls back to the
transcript it captured from hooks.
"""
from __future__ import annotations

from typing import Any, Callable, Optional


def active_agent() -> Any:
    """The AIAgent running the current turn (bound by ``turn_facade`` around the whole turn)."""
    try:
        from agent.subagent_lifecycle import get_active_subagent_parent
    except Exception:
        return None
    try:
        return get_active_subagent_parent()
    except Exception:
        return None


def current_tool_call_id() -> str:
    """Id of the tool call being executed (bound by ``model_tools._approval_observability``)."""
    try:
        from tools import approval_context
        var = getattr(approval_context, "_approval_tool_call_id", None)
        return str(var.get() or "") if var is not None else ""
    except Exception:
        return ""


def egress_redactor() -> Callable[[str], Optional[str]]:
    """Hermes' outbound scrub (``redact_for_egress``); ``None`` means "unsafe, do not send"."""
    try:
        from agent.redact import REDACTION_UNAVAILABLE, redact_for_egress
    except Exception:
        return lambda _text: None

    def _redact(text: str) -> Optional[str]:
        out = redact_for_egress(text)
        return None if out == REDACTION_UNAVAILABLE else out

    return _redact


def aux_route(task_key: str) -> str:
    """Human label of the configured route for ``auxiliary.<task_key>`` (for /advisor status)."""
    try:
        from hermes_cli.config import load_config_readonly
        cfg = ((load_config_readonly() or {}).get("auxiliary") or {}).get(task_key) or {}
    except Exception:
        cfg = {}
    provider = str(cfg.get("provider") or "auto")
    model = str(cfg.get("model") or "default")
    effort = cfg.get("reasoning_effort")
    chain = cfg.get("fallback_chain") or []
    label = f"{provider}/{model}"
    if effort:
        label += f" (reasoning {effort})"
    if chain:
        fallbacks = ", ".join(f"{c.get('provider')}/{c.get('model')}" for c in chain if isinstance(c, dict))
        label += f", fallback {fallbacks}"
    return label
