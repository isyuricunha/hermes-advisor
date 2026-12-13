"""Core of the advisor plugin: transcript capture, rendering, limits, the advisor call, stats.

Everything here is plain Python with injected collaborators (llm, settings reader, state, redactor)
so it can be unit tested without a running Hermes. ``__init__.py`` wires it to the plugin context.
"""
from __future__ import annotations

import json
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from . import prompts

TASK_KEY = "advisor_review"
TOOL_NAME = "advisor"
TOOLSET = "advisor_review"

# Tags the advisor prompt treats as structure; the same strings inside session data are defused.
_STRUCTURE_TAGS = ("executor_system_prompt", "tools", "transcript", "request", "question")
_TAG_RE = re.compile(r"<(/?)(" + "|".join(_STRUCTURE_TAGS) + r")(\s*>)", re.IGNORECASE)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

DEFAULTS: Dict[str, Any] = {
    "enabled": False,
    "max_calls_per_turn": 3,
    "max_calls_per_session": 12,
    "system_prompt_chars": 40_000,
    "transcript_chars": 240_000,
    "current_turn_result_chars": 8_000,
    "older_result_chars": 1_500,
    "message_chars": 8_000,
    "tool_args_chars": 2_000,
    "question_chars": 2_000,
    "advice_chars": 4_000,
    "max_tokens": 4_096,
    "timeout_seconds": 240,
    "recent_records": 25,
}


@dataclass(frozen=True)
class Settings:
    enabled: bool = False
    max_calls_per_turn: int = 3
    max_calls_per_session: int = 12
    system_prompt_chars: int = 40_000
    transcript_chars: int = 240_000
    current_turn_result_chars: int = 8_000
    older_result_chars: int = 1_500
    message_chars: int = 8_000
    tool_args_chars: int = 2_000
    question_chars: int = 2_000
    advice_chars: int = 4_000
    max_tokens: int = 4_096
    timeout_seconds: int = 240
    recent_records: int = 25

    @classmethod
    def load(cls, get: Callable[[str, Any], Any]) -> "Settings":
        """Read every field through ``get(key, default)``; bad values fall back to the default."""
        values: Dict[str, Any] = {}
        for key, default in DEFAULTS.items():
            raw = get(key, default)
            if isinstance(default, bool):
                values[key] = _as_bool(raw, default)
            else:
                values[key] = _as_positive_int(raw, default)
        return cls(**values)


def _as_bool(raw: Any, default: bool) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
    return default


def _as_positive_int(raw: Any, default: int) -> int:
    if isinstance(raw, bool):
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _get(obj: Any, key: str, default: Any = None) -> Any:
    """Read ``key`` from a dict or an attribute-style object (provider SDK messages)."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def head_tail(text: str, limit: int) -> str:
    """Trim ``text`` to ``limit`` chars keeping its head and tail (errors often sit at the end)."""
    if len(text) <= limit:
        return text
    marker = f"\n[... {len(text) - limit} chars cut ...]\n"
    room = max(limit - len(marker), 0)
    head = int(room * 0.7)
    tail = room - head
    return text[:head] + marker + (text[-tail:] if tail else "")


def defuse_tags(text: str) -> str:
    """Make structure tags inside session data inert so data cannot close or open a block."""
    return _TAG_RE.sub(lambda m: f"<{m.group(1)}{m.group(2)}_data{m.group(3)}", text)


def strip_think(text: str) -> str:
    return _THINK_RE.sub("", text or "").strip()


def content_text(content: Any) -> str:
    """Text of a message ``content`` (string or multimodal parts); non-text parts become markers."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
                continue
            kind = _get(part, "type", "")
            if kind in ("text", "input_text", "output_text"):
                parts.append(str(_get(part, "text", "") or ""))
            elif kind:
                parts.append(f"[{kind} omitted]")
        return "\n".join(p for p in parts if p)
    if isinstance(content, dict):
        return str(content.get("text") or content.get("content") or "")
    return str(content)


def normalize_tool_calls(tool_calls: Any) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for call in tool_calls or []:
        fn = _get(call, "function", None)
        name = _get(fn, "name", None) or _get(call, "name", "") or ""
        args = _get(fn, "arguments", None)
        if args is None:
            args = _get(call, "arguments", "")
        if not isinstance(args, str):
            try:
                args = json.dumps(args, ensure_ascii=False)
            except (TypeError, ValueError):
                args = str(args)
        out.append({"id": str(_get(call, "id", "") or ""), "name": str(name), "arguments": args})
    return out


def normalize_assistant(message: Any) -> Optional[Dict[str, Any]]:
    """Plain-dict copy of an assistant message (dict or SDK object), or None when empty."""
    if message is None:
        return None
    calls = normalize_tool_calls(_get(message, "tool_calls", None))
    text = content_text(_get(message, "content", None))
    if not calls and not text.strip():
        return None
    msg: Dict[str, Any] = {"role": "assistant", "content": text}
    if calls:
        msg["tool_calls"] = [
            {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
            for c in calls
        ]
    return msg


def contains_tool_call(messages: Iterable[Any], tool_call_id: str) -> bool:
    if not tool_call_id:
        return False
    for message in messages or []:
        if _get(message, "role") != "assistant":
            continue
        for call in normalize_tool_calls(_get(message, "tool_calls", None)):
            if call["id"] == tool_call_id:
                return True
    return False


# ---------------------------------------------------------------------------
# Session capture (fed by hooks, read by the tool)
# ---------------------------------------------------------------------------

@dataclass
class TurnStash:
    history: List[Any]
    user_message: Any
    assistant: Optional[Dict[str, Any]] = None
    started_at: float = field(default_factory=time.time)


class SessionCapture:
    """Per-session snapshot of the current turn, bounded LRU, thread-safe.

    ``pre_llm_call`` fires once per turn with the history before the turn and the new user message;
    ``post_api_request`` gives the latest assistant message (the one that called the advisor).
    The live list ``parent_agent._session_messages`` is preferred when it already holds the call.
    """

    def __init__(self, max_sessions: int = 64) -> None:
        self._lock = threading.Lock()
        self._turns: "OrderedDict[str, TurnStash]" = OrderedDict()
        self._max = max_sessions

    def begin_turn(self, session_id: str, history: Any, user_message: Any) -> None:
        if not session_id:
            return
        stash = TurnStash(history=list(history or []), user_message=user_message)
        with self._lock:
            self._turns[session_id] = stash
            self._turns.move_to_end(session_id)
            while len(self._turns) > self._max:
                self._turns.popitem(last=False)

    def record_assistant(self, session_id: str, assistant_message: Any) -> None:
        if not session_id:
            return
        msg = normalize_assistant(assistant_message)
        if msg is None:
            return
        with self._lock:
            stash = self._turns.get(session_id)
            if stash is not None:
                stash.assistant = msg

    def get(self, session_id: str) -> Optional[TurnStash]:
        with self._lock:
            return self._turns.get(session_id)

    def sessions(self) -> int:
        with self._lock:
            return len(self._turns)


def resolve_messages(parent_agent: Any, capture: SessionCapture, session_id: str,
                     tool_call_id: str) -> Tuple[List[Any], str]:
    """Pick the most complete view of the session: (messages, source label)."""
    live = getattr(parent_agent, "_session_messages", None) if parent_agent is not None else None
    live = list(live) if isinstance(live, list) else []
    if live and contains_tool_call(live, tool_call_id):
        return live, "live"
    stash = capture.get(session_id)
    if stash is not None:
        user_text = content_text(stash.user_message).strip()
        messages: Optional[List[Any]] = None
        source = "captured"
        if live and user_text:
            # The live list may lag one tool round but already hold this turn (hooks such as the
            # recency anchor append text to the stored user message, hence startswith).
            idx = _turn_start_index(live)
            if idx is not None and content_text(_get(live[idx], "content")).strip().startswith(user_text):
                messages, source = list(live), "live+captured"
        if messages is None:
            messages = list(stash.history)
            if user_text:
                messages.append({"role": "user", "content": stash.user_message})
        assistant = stash.assistant
        if assistant is not None and tool_call_id and contains_tool_call([assistant], tool_call_id) \
                and not contains_tool_call(messages, tool_call_id):
            messages.append(assistant)
        return messages, source
    return live, "live-stale" if live else "empty"


# ---------------------------------------------------------------------------
# Transcript rendering
# ---------------------------------------------------------------------------

def _turn_start_index(messages: List[Any]) -> Optional[int]:
    for index in range(len(messages) - 1, -1, -1):
        if _get(messages[index], "role") == "user" and content_text(_get(messages[index], "content")).strip():
            return index
    return None


def _tool_names_by_id(messages: List[Any]) -> Dict[str, str]:
    names: Dict[str, str] = {}
    for message in messages:
        if _get(message, "role") == "assistant":
            for call in normalize_tool_calls(_get(message, "tool_calls", None)):
                if call["id"]:
                    names[call["id"]] = call["name"]
    return names


def _render_message(message: Any, names: Dict[str, str], *, result_cap: int, message_cap: int,
                    args_cap: int) -> str:
    role = _get(message, "role", "")
    text = content_text(_get(message, "content", None))
    if role == "user":
        return "[USER]\n" + head_tail(text, message_cap)
    if role == "assistant":
        lines: List[str] = []
        clean = strip_think(text)
        if clean:
            lines.append("[ASSISTANT]\n" + head_tail(clean, message_cap))
        for call in normalize_tool_calls(_get(message, "tool_calls", None)):
            lines.append(f"[TOOL CALL] {call['name']} {head_tail(call['arguments'], args_cap)}")
        return "\n".join(lines)
    if role == "tool":
        call_id = str(_get(message, "tool_call_id", "") or "")
        name = _get(message, "name", None) or _get(message, "tool_name", None) or names.get(call_id, "tool")
        return f"[TOOL RESULT] {name}\n" + head_tail(text, result_cap)
    if role == "system":
        return "[SYSTEM NOTE]\n" + head_tail(text, message_cap)
    return f"[{str(role).upper() or 'MESSAGE'}]\n" + head_tail(text, message_cap)


@dataclass
class RenderStats:
    messages_total: int = 0
    messages_included: int = 0
    omitted_earlier: int = 0
    omitted_in_turn: int = 0
    chars: int = 0


def render_transcript(messages: List[Any], settings: Settings) -> Tuple[str, RenderStats]:
    """Render the session for the advisor within ``settings.transcript_chars``.

    The current turn (from the last user message) is kept with generous caps; earlier history is
    added newest first with tighter caps until the budget runs out.
    """
    stats = RenderStats(messages_total=len(messages))
    names = _tool_names_by_id(messages)
    budget = settings.transcript_chars
    start = _turn_start_index(messages)
    start = 0 if start is None else start

    def render(msg: Any, current: bool) -> str:
        cap = settings.current_turn_result_chars if current else settings.older_result_chars
        block = _render_message(msg, names, result_cap=cap, message_cap=settings.message_chars,
                                args_cap=settings.tool_args_chars)
        return defuse_tags(block)

    current_blocks = [b for b in (render(m, True) for m in messages[start:]) if b]
    sep = 2  # "\n\n" between blocks
    current_len = sum(len(b) + sep for b in current_blocks)
    if current_blocks and current_len > budget:
        # Keep the turn's opening user message and as many of the latest blocks as fit.
        first, rest = current_blocks[0], current_blocks[1:]
        kept: List[str] = []
        room = budget - len(first) - sep - 80
        for block in reversed(rest):
            if len(block) + sep > room:
                break
            kept.append(block)
            room -= len(block) + sep
        kept.reverse()
        stats.omitted_in_turn = len(rest) - len(kept)
        marker = f"[... {stats.omitted_in_turn} earlier steps of this turn omitted for length ...]"
        current_blocks = [first, marker] + kept if stats.omitted_in_turn else [first] + kept
        current_len = sum(len(b) + sep for b in current_blocks)

    earlier: List[str] = []
    room = budget - current_len - 100  # leaves room for the "omitted" marker
    index = start - 1
    while index >= 0:
        block = render(messages[index], False)
        if block:
            if len(block) + sep > room:
                break
            earlier.append(block)
            room -= len(block) + sep
        index -= 1
    stats.omitted_earlier = index + 1
    earlier.reverse()
    blocks: List[str] = []
    if stats.omitted_earlier:
        blocks.append(f"[... {stats.omitted_earlier} earlier messages omitted for length ...]")
    blocks.extend(earlier)
    blocks.extend(current_blocks)
    text = "\n\n".join(blocks)
    stats.messages_included = len(earlier) + len([b for b in current_blocks if not b.startswith("[... ")])
    stats.chars = len(text)
    return text, stats


def tool_names(parent_agent: Any) -> List[str]:
    names: List[str] = []
    for tool in getattr(parent_agent, "tools", None) or []:
        fn = _get(tool, "function", None)
        name = _get(fn, "name", None) or _get(tool, "name", None)
        if name:
            names.append(str(name))
    return sorted(set(names))


def build_request(*, system_prompt: str, tools: List[str], transcript: str, question: str,
                  settings: Settings) -> List[Dict[str, str]]:
    sp = head_tail(system_prompt or "", settings.system_prompt_chars)
    q = head_tail((question or "").strip(), settings.question_chars)
    request = prompts.REQUEST_QUESTION.format(question=defuse_tags(q)) if q else prompts.REQUEST_GENERAL
    body = (
        f"<executor_system_prompt>\n{defuse_tags(sp) or '(not available)'}\n</executor_system_prompt>\n\n"
        f"<tools>\n{', '.join(tools) if tools else '(not available)'}\n</tools>\n\n"
        f"<transcript>\n{transcript or '(empty)'}\n</transcript>\n\n"
        f"<request>\n{request}\n{prompts.REQUEST_FOOTER}\n</request>"
    )
    return [{"role": "system", "content": prompts.ADVISOR_SYSTEM}, {"role": "user", "content": body}]


# ---------------------------------------------------------------------------
# Limits and stats
# ---------------------------------------------------------------------------

class CallBudget:
    """Per-turn and per-session call counters (in memory; a restart starts fresh)."""

    def __init__(self, max_sessions: int = 256) -> None:
        self._lock = threading.Lock()
        self._turn: "OrderedDict[str, int]" = OrderedDict()
        self._session: "OrderedDict[str, int]" = OrderedDict()
        self._max = max_sessions

    def begin_turn(self, session_id: str) -> None:
        with self._lock:
            self._turn[session_id] = 0
            self._trim()

    def try_acquire(self, session_id: str, settings: Settings) -> Tuple[bool, str, int]:
        """Count one call if allowed: (allowed, reason, calls_left_this_turn)."""
        with self._lock:
            turn = self._turn.get(session_id, 0)
            total = self._session.get(session_id, 0)
            if turn >= settings.max_calls_per_turn:
                return False, f"advisor limit reached for this turn ({settings.max_calls_per_turn} calls)", 0
            if total >= settings.max_calls_per_session:
                return False, f"advisor limit reached for this session ({settings.max_calls_per_session} calls)", 0
            self._turn[session_id] = turn + 1
            self._session[session_id] = total + 1
            self._turn.move_to_end(session_id)
            self._session.move_to_end(session_id)
            self._trim()
            left = min(settings.max_calls_per_turn - turn - 1, settings.max_calls_per_session - total - 1)
            return True, "", max(left, 0)

    def usage(self, session_id: str) -> Tuple[int, int]:
        with self._lock:
            return self._turn.get(session_id, 0), self._session.get(session_id, 0)

    def _trim(self) -> None:
        for book in (self._turn, self._session):
            while len(book) > self._max:
                book.popitem(last=False)


class Stats:
    """Durable counters and recent call records in the plugin's state store."""

    def __init__(self, state: Any) -> None:
        self._state = state
        self._lock = threading.Lock()

    def record(self, entry: Dict[str, Any], keep: int) -> None:
        with self._lock:
            try:
                totals = dict(self._state.get("totals", {}) or {})
                outcome = entry.get("outcome", "error")
                totals["calls"] = int(totals.get("calls", 0)) + 1
                totals[outcome] = int(totals.get(outcome, 0)) + 1
                if entry.get("latency_s") is not None:
                    totals["latency_s_sum"] = round(float(totals.get("latency_s_sum", 0.0)) + float(entry["latency_s"]), 1)
                recent = list(self._state.get("recent", []) or [])
                recent.append(entry)
                self._state.set("totals", totals)
                self._state.set("recent", recent[-keep:])
            except Exception:
                pass  # stats are best effort; never fail the advisor call over them

    def totals(self) -> Dict[str, Any]:
        try:
            return dict(self._state.get("totals", {}) or {})
        except Exception:
            return {}

    def recent(self) -> List[Dict[str, Any]]:
        try:
            return list(self._state.get("recent", []) or [])
        except Exception:
            return []


# ---------------------------------------------------------------------------
# The advisor
# ---------------------------------------------------------------------------

def _short(text: str, limit: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


class Advisor:
    def __init__(self, *, llm: Any, settings_loader: Callable[[], Settings], stats: Stats,
                 redactor: Callable[[str], Optional[str]], capture: Optional[SessionCapture] = None,
                 budget: Optional[CallBudget] = None, clock: Callable[[], float] = time.monotonic,
                 task_key: str = TASK_KEY) -> None:
        self.task_key = task_key
        self.llm = llm
        self.load_settings = settings_loader
        self.stats = stats
        self.redact = redactor
        self.capture = capture or SessionCapture()
        self.budget = budget or CallBudget()
        self.clock = clock

    # -- hooks ---------------------------------------------------------------
    def on_turn_start(self, session_id: str = "", conversation_history: Any = None,
                      user_message: Any = None, **_: Any) -> None:
        if not session_id:
            return
        self.capture.begin_turn(session_id, conversation_history, user_message)
        self.budget.begin_turn(session_id)

    def on_api_response(self, session_id: str = "", assistant_message: Any = None, **_: Any) -> None:
        self.capture.record_assistant(session_id, assistant_message)

    # -- tool ------------------------------------------------------------------
    def consult(self, args: Dict[str, Any], *, session_id: str = "", tool_call_id: str = "",
                parent_agent: Any = None) -> str:
        settings = self.load_settings()
        question = str((args or {}).get("question") or "").strip()
        session_id = session_id or str(getattr(parent_agent, "session_id", "") or "")
        base = {"ts": int(time.time()), "question": "(specific review)" if question else "(general review)"}
        if not settings.enabled:
            return self._fail(base, "disabled", "the advisor is turned off (/advisor on enables it)", settings)
        allowed, reason, left = self.budget.try_acquire(session_id or "unknown", settings)
        if not allowed:
            return self._fail(base, "limited", reason, settings)

        messages, source = resolve_messages(parent_agent, self.capture, session_id, tool_call_id)
        transcript, rstats = render_transcript(messages, settings)
        system_prompt = str(getattr(parent_agent, "_cached_system_prompt", "") or "")
        request = build_request(system_prompt=system_prompt, tools=tool_names(parent_agent),
                                transcript=transcript, question=question, settings=settings)
        redacted = self.redact(request[1]["content"])
        if not redacted:
            return self._fail(base, "error", "could not redact the session safely, nothing was sent", settings)
        request[1]["content"] = redacted
        base.update(source=source, transcript_chars=rstats.chars, omitted=rstats.omitted_earlier + rstats.omitted_in_turn)

        started = self.clock()
        try:
            result = self.llm.complete(request, task=self.task_key, max_tokens=settings.max_tokens,
                                       timeout=float(settings.timeout_seconds), purpose="advisor")
        except Exception as exc:  # provider down, trust error, timeout...
            base["latency_s"] = round(self.clock() - started, 1)
            return self._fail(base, "error", "advisor unavailable; inspect provider availability and configuration", settings)
        latency = round(self.clock() - started, 1)
        advice = self.redact(strip_think(getattr(result, "text", "") or "")) or ""
        advice = advice if len(advice) <= settings.advice_chars else advice[: settings.advice_chars] + " [cut]"
        model = "/".join(p for p in (getattr(result, "provider", ""), getattr(result, "model", "")) if p)
        base.update(latency_s=latency, model=model)
        if not advice:
            return self._fail(base, "error", "the advisor returned an empty reply", settings)
        usage = getattr(result, "usage", None)
        base.update(outcome="ok", advice=advice[:2000],
                    tokens=int(getattr(usage, "total_tokens", 0) or 0) if usage is not None else 0)
        self.stats.record(base, settings.recent_records)
        return json.dumps({"advice": advice, "advisor_model": model, "calls_left_this_turn": left,
                           "note": prompts.RESULT_NOTE}, ensure_ascii=False)

    def _fail(self, base: Dict[str, Any], outcome: str, message: str, settings: Settings) -> str:
        entry = dict(base, outcome=outcome, error=message)
        if outcome != "disabled":
            self.stats.record(entry, settings.recent_records)
        return json.dumps({"error": message, "note": "Continue with your own judgment."}, ensure_ascii=False)

    # -- /advisor ---------------------------------------------------------------
    def status_text(self, route: str) -> str:
        settings = self.load_settings()
        totals = self.stats.totals()
        calls = int(totals.get("calls", 0))
        ok = int(totals.get("ok", 0))
        avg = (float(totals.get("latency_s_sum", 0.0)) / ok) if ok else 0.0
        lines = [
            f"Advisor: {'on' if settings.enabled else 'off'} · model: {route}",
            f"Limits: {settings.max_calls_per_turn} per turn, {settings.max_calls_per_session} per session",
            f"Calls: {calls} total · {ok} ok · {int(totals.get('error', 0))} failed · "
            f"{int(totals.get('limited', 0))} over the limit · avg {avg:.1f}s",
        ]
        recent = self.stats.recent()[-5:]
        if recent:
            lines.append("Recent:")
            for entry in reversed(recent):
                when = time.strftime("%d/%m %H:%M", time.localtime(int(entry.get("ts", 0))))
                what = entry.get("question") or "(general review)"
                tail = f"{entry.get('latency_s', '?')}s" if entry.get("outcome") == "ok" else entry.get("error", "")
                lines.append(f"  {when} {entry.get('outcome')} · {_short(what, 60)} · {_short(str(tail), 80)}")
        return "\n".join(lines)

    def last_text(self) -> str:
        for entry in reversed(self.stats.recent()):
            if entry.get("outcome") == "ok":
                when = time.strftime("%d/%m %H:%M", time.localtime(int(entry.get("ts", 0))))
                q = entry.get("question") or "(general review)"
                return f"Last advice ({when}, {entry.get('model', '')}, {entry.get('latency_s')}s)\nQuestion: {q}\n\n{entry.get('advice', '')}"
        return "No advice recorded yet."
