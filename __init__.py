"""advisor: Independent reviewer tool for Hermes.

The executor calls ``advisor`` at decision points; the plugin forwards a bounded session transcript (system
prompt, tool names, every message, tool call and result) to a stronger model routed through the
``auxiliary.advisor_review`` slot and returns its short advice as the tool result.
"""
from __future__ import annotations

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

    advisor = core.Advisor(
        llm=ctx.llm, settings_loader=settings, stats=core.Stats(ctx.state), redactor=host.egress_redactor(),
    )

    ctx.register_auxiliary_task(
        core.TASK_KEY,
        display_name="Advisor",
        description="Stronger model consulted by the advisor tool at decision points",
        defaults={"provider": "auto", "model": "", "timeout": 240},
    )

    def handle(args: dict, session_id: str = "", **_kwargs: Any) -> str:
        return advisor.consult(args or {}, session_id=session_id or "",
                               tool_call_id=host.current_tool_call_id(), parent_agent=host.active_agent())

    ctx.register_tool(
        name=core.TOOL_NAME, toolset=core.TOOLSET, schema=SCHEMA, handler=handle,
        check_fn=lambda: settings().enabled, description=prompts.TOOL_DESCRIPTION, emoji="🧭",
    )

    ctx.register_hook("pre_llm_call", advisor.on_turn_start)
    ctx.register_hook("post_api_request", advisor.on_api_response)

    def timing_section(_info: Any) -> str:
        return prompts.TIMING_SECTION if settings().enabled else ""

    ctx.register_system_prompt_section("advisor.timing", timing_section, max_chars=4000)

    def command(raw_args: str = "") -> str:
        arg = (raw_args or "").strip().lower()
        if arg in ("", "status"):
            return advisor.status_text(host.aux_route(core.TASK_KEY))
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
