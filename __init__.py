"""advisor: Independent reviewer tool for Hermes.

The executor calls ``advisor`` at decision points; the plugin forwards a bounded session transcript (system
prompt, tool names, every message, tool call and result) to a stronger model routed through the
``auxiliary.advisor_review`` slot and returns its short advice as the tool result.
"""
from __future__ import annotations

import re
from typing import Any

from . import core, host, prompts

SCHEMA = {
    "name": core.TOOL_NAME,
    "description": prompts.TOOL_DESCRIPTION,
    "parameters": {
        "type": "object",
        "properties": {"question": {"type": "string", "description": prompts.QUESTION_DESCRIPTION}},
        "required": [],
    },
}

USAGE = "Usage: /advisor [status|on|off|last]"


def register(ctx: Any) -> None:
    from pathlib import Path
    ctx.register_skill('consulting-advisor', Path(__file__).resolve().parent / "skills" / 'consulting-advisor' / "SKILL.md", description='Consult and evaluate advisor feedback at decision points.')
    def settings() -> core.Settings:
        return core.Settings.load(lambda key, default: ctx.get_config(key, default))

    route = ctx.get_config("route", core.TASK_KEY)
    if not isinstance(route, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,39}_advisor", route):
        route = core.TASK_KEY
    guidance = ctx.get_config("report_guidance", "")
    advisor = core.Advisor(
        task_key=route,
        llm=ctx.llm, settings_loader=settings, stats=core.Stats(ctx.state), redactor=host.egress_redactor(),
    )

    ctx.register_auxiliary_task(
        route,
        display_name="Advisor",
        description="Stronger model consulted by the advisor tool at decision points",
        defaults={"provider": "auto", "model": "", "timeout": 240},
    )

    def handle(args: dict, session_id: str = "", **_kwargs: Any) -> str:
        return advisor.consult(args or {}, session_id=session_id or "",
                               tool_call_id=host.current_tool_call_id(), parent_agent=host.active_agent())

    ctx.register_tool(
        name=core.TOOL_NAME, toolset=route, schema=SCHEMA, handler=handle,
        check_fn=lambda: settings().enabled, description=prompts.TOOL_DESCRIPTION, emoji="🧭",
    )

    ctx.register_hook("pre_llm_call", advisor.on_turn_start)
    ctx.register_hook("post_api_request", advisor.on_api_response)

    def timing_section(_info: Any) -> str:
        if not settings().enabled:
            return ""
        if isinstance(guidance, str) and guidance.strip():
            return prompts.TIMING_SECTION.rsplit("\n", 1)[0] + "\n" + guidance.strip()
        return prompts.TIMING_SECTION

    ctx.register_system_prompt_section("advisor.timing", timing_section, max_chars=4000)

    def command(raw_args: str = "") -> str:
        arg = (raw_args or "").strip().lower()
        if arg in ("", "status"):
            return advisor.status_text(host.aux_route(route))
        if arg == "on":
            ctx.set_config("enabled", True)
            return ("Advisor turned on. New sessions get the tool and its guidance; a session that "
                    "started with it off needs /new to see it.")
        if arg == "off":
            ctx.set_config("enabled", False)
            return ("Advisor turned off. Calls are refused from now on; new sessions also drop the "
                    "tool and its guidance.")
        if arg == "last":
            return advisor.last_text()
        return USAGE

    ctx.register_command("advisor", command, description="Advisor status, on/off and the last advice",
                         args_hint="[status|on|off|last]")
