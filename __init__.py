"""status-line -- sends a customizable status line as a separate Discord
message after each response.

Template is configured in config.yaml alongside this file.

Available variables: {duration}, {ctx_pct}, {tokens}, {model}, {call_count}, {input_tokens}, {output_tokens}, {total_tokens}, {cache_pct}, {finish_reason}, {msg_count}, {tool_calls}, {chars}, {provider}, {session_id}

Enable/disable: load or unload the plugin. Plugin exists = enabled.
Remove from ~/.hermes/plugins/ to disable.
"""

import logging
from pathlib import Path
from typing import Any

# PyYAML is not in the Hermes venv since Python 3.14; ruamel.yaml is.
from ruamel.yaml import YAML

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

_DEFAULT_TEMPLATE = "> -# *{duration} ⋅ {ctx_pct} ⋅ {tokens} ⋅ {model}*"
_config_cache: dict | None = None


def _get_template() -> str:
    global _config_cache
    if _config_cache is None:
        try:
            with open(Path(__file__).parent / "config.yaml") as f:
                _config_cache = YAML(typ="safe").load(f) or {}
        except Exception:
            _config_cache = {}
    return _config_cache.get("template", _DEFAULT_TEMPLATE)

# ---------------------------------------------------------------------------
# Accumulator
# ---------------------------------------------------------------------------

_accumulator: dict = {}


def _reset() -> None:
    _accumulator.clear()


# ---------------------------------------------------------------------------
# Context window lookup (cached per model)
# ---------------------------------------------------------------------------

_ctx_window_cache: dict = {}


def _get_context_window(provider: str, model: str) -> int:
    cache_key = f"{provider}/{model}"
    if cache_key in _ctx_window_cache:
        return _ctx_window_cache[cache_key]

    try:
        from agent.models_dev import get_model_capabilities
        caps = get_model_capabilities(provider, model)
        window = caps.context_window if caps else 0
    except Exception:
        window = 0

    # Fallback: try reading context_length from Hermes config
    if not window:
        try:
            from hermes_cli.config import read_raw_config
            cfg = read_raw_config()
            ctx = (cfg or {}).get('model', {}).get('context_length')
            if ctx:
                window = int(ctx)
        except Exception:
            pass

    _ctx_window_cache[cache_key] = window
    return window


def _format_ctx_pct(input_tokens: int, ctx_window: int) -> str:
    if not ctx_window:
        return "?%"
    pct = (input_tokens / ctx_window) * 100 if ctx_window else 0.0
    if input_tokens > 0 and pct < 1:
        return "<1%"
    if pct < 10:
        return "0%" if input_tokens == 0 else f"{pct:.1f}%"
    return f"{pct:.0f}%"


# ---------------------------------------------------------------------------
# Token formatting
# ---------------------------------------------------------------------------


def _fmt_tokens(count: int) -> str:
    if count >= 1_000_000:
        return f"{count // 1_000_000}M"
    if count >= 1_000:
        val = count / 1_000
        return f"{val:.0f}K" if val >= 10 else f"{val:.1f}K"
    return str(count)


# ---------------------------------------------------------------------------
# Time formatting
# ---------------------------------------------------------------------------


def _fmt_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    if seconds < 3600:
        m, s = divmod(int(seconds), 60)
        return f"{m}m {s}s"
    h, remainder = divmod(int(seconds), 3600)
    m = remainder // 60
    return f"{h}h {m}m"


# ---------------------------------------------------------------------------
# Monkey-patch state (lazy — adapter loads after plugin register())
# ---------------------------------------------------------------------------

_PATCHED: bool = False


async def _dispatch_followup(self, chat_id: str, metadata: Any) -> None:
    """Send the status line as a bare follow-up message."""
    try:
        line = _build_status_line()
        logger.debug("status-line: [diag] dispatch chat=%s line=%r", chat_id, line)
        if line:
            res = await self.send(chat_id, line, reply_to=None, metadata=metadata)
            logger.debug(
                "status-line: [diag] send result success=%s error=%s msg_id=%s",
                getattr(res, "success", None), getattr(res, "error", None),
                getattr(res, "message_id", None),
            )
    except Exception:
        logger.warning("status-line: failed to send follow-up", exc_info=True)


def _apply_patch() -> None:
    """Import DiscordAdapter and apply the completion-hook patch.
    
    Called lazily on first use because the Discord platform adapter is
    deferred-loaded and may not be available during plugin register().
    """
    global _PATCHED

    # The gateway's plugin loader registers the Discord adapter under its
    # loader-namespace name (e.g. `hermes_plugins.platforms__discord.adapter`),
    # which is a DIFFERENT module object than the editable-install namespace
    # (`plugins.platforms.discord.adapter`). Patching the wrong object is
    # invisible to the gateway. So: find the live module in sys.modules.
    import sys

    adapter_mod = sys.modules.get("hermes_plugins.platforms__discord.adapter")
    if adapter_mod is None:
        for name, mod in sys.modules.items():
            if "discord" in name and "adapter" in name and hasattr(mod, "DiscordAdapter"):
                adapter_mod = mod
                break
    if adapter_mod is None:
        # Platform not loaded yet — caller retries on next hook invocation
        return

    DiscordAdapter = adapter_mod.DiscordAdapter
    # Guard: never patch twice (module state resets across gateway restarts)
    if getattr(DiscordAdapter.on_processing_complete, "__name__", "") == "_patched_complete":
        _PATCHED = True
        return

    # Single emitter: the per-turn completion hook fires exactly once per
    # turn (streamed AND non-streamed). The old send-patch was a second
    # emitter and raced the completion hook into double-posting, so it is
    # gone. _build_status_line() is consume-on-read.
    _orig_complete = DiscordAdapter.on_processing_complete

    async def _patched_complete(self, event, outcome):
        # [diag] per-call sentinel (DEBUG): proves the runtime invokes this exact wrapper object.
        logger.debug(
            "status-line: [diag] completion hook fired outcome=%s runtime_class=%s class_id=%d",
            getattr(outcome, "name", "?"), type(self).__module__, id(type(self)),
        )
        # No try/finally: a `return` in `finally` swallowed exceptions from the original hook.
        await _orig_complete(self, event, outcome)
        if getattr(outcome, "name", "") != "SUCCESS":
            return
        source = getattr(event, "source", None)
        chat_id = getattr(source, "thread_id", None) or getattr(source, "chat_id", None)
        if chat_id:
            await _dispatch_followup(self, chat_id, {})

    DiscordAdapter.on_processing_complete = _patched_complete
    _PATCHED = True
    logger.info("status-line: DiscordAdapter.on_processing_complete patched (deferred) "
                "mod=%s class_id=%d method_id=%d",
                getattr(adapter_mod, "__name__", "?"), id(DiscordAdapter),
                id(DiscordAdapter.on_processing_complete))


# ---------------------------------------------------------------------------
# Hook handler
# ---------------------------------------------------------------------------


def _on_post_api_request(**kwargs) -> None:
    # One-shot lazy patch: first hook call tries to install the
    # monkey-patch.  By this point the Discord adapter should be loaded.
    if not _PATCHED:
        _apply_patch()

    acc = _accumulator
    acc["total_duration"] = acc.get("total_duration", 0.0) + float(kwargs.get("api_duration", 0))
    acc["call_count"] = acc.get("call_count", 0) + 1
    for acc_key, kwarg, default in (
        ("last_usage", "usage", None),
        ("finish_reason", "finish_reason", ""),
        ("session_id", "session_id", ""),
        ("message_count", "message_count", 0),
        ("content_chars", "assistant_content_chars", 0),
        ("tool_call_count", "assistant_tool_call_count", 0),
    ):
        acc[acc_key] = kwargs.get(kwarg, default)
    acc["last_model"] = kwargs.get("response_model") or kwargs.get("model", "?")
    acc["last_provider"] = kwargs.get("provider", "")


# ---------------------------------------------------------------------------
# Status line builder
# ---------------------------------------------------------------------------


def _shorten_session_id(session_id: str) -> str:
    """Shorten a session id GitHub-style: last segment, first 7 chars + '…'."""
    if not session_id:
        return ""
    tail = session_id.rsplit(":", 1)[-1]
    return tail[:7] + "…" if len(tail) > 7 else tail


def _build_status_line() -> str:
    """Read and clear the accumulator. Return formatted status line or ''."""
    stats = dict(_accumulator)
    _reset()

    if not stats or not stats.get("last_model"):
        return ""

    duration = _fmt_duration(stats["total_duration"])

    usage = stats.get("last_usage") or {}
    # prompt_tokens = true prompt occupancy (input + cache_read + cache_write).
    # input_tokens is the BILLING figure with cached tokens subtracted — with
    # prompt caching enabled it is a few hundred delta tokens on cached turns,
    # which made ctx% read "<1%" forever. Always prefer the total.
    input_tokens = usage.get("prompt_tokens", 0) or usage.get("input_tokens", 0) or 0
    output_tokens = usage.get("output_tokens", 0) or 0
    total_tokens = usage.get("total_tokens", 0) or 0
    cache_read = usage.get("cache_read_tokens", 0) or 0
    provider = stats.get("last_provider", "")
    model = stats.get("last_model", "?")

    ctx_window = _get_context_window(provider, model)
    if ctx_window and input_tokens is not None:
        ctx_pct = _format_ctx_pct(int(input_tokens), ctx_window)
        tokens = f"( {_fmt_tokens(int(input_tokens))}/{_fmt_tokens(ctx_window)} )"
    else:
        ctx_pct = "?%"
        tokens = ""

    if "/" in model and not model.startswith("/"):
        model = model.split("/")[-1]

    call_count = str(stats.get("call_count", 1))
    finish_reason = stats.get("finish_reason") or ""
    msg_count = str(stats.get("message_count", 0))
    tool_calls = str(stats.get("tool_call_count", 0))
    chars = _fmt_tokens(stats.get("content_chars", 0))
    cache_pct = f"{int(cache_read / input_tokens * 100)}%" if cache_read and input_tokens else ""

    variables = {
        "duration": duration,
        "ctx_pct": ctx_pct,
        "tokens": tokens,
        "model": model,
        "call_count": call_count,
        "input_tokens": _fmt_tokens(input_tokens),
        "output_tokens": _fmt_tokens(output_tokens),
        "total_tokens": _fmt_tokens(total_tokens),
        "cache_pct": cache_pct,
        "finish_reason": finish_reason,
        "msg_count": msg_count,
        "tool_calls": tool_calls,
        "chars": chars,
        "provider": provider,
        "session_id": _shorten_session_id(stats.get("session_id", "")),
    }

    template = _get_template()
    try:
        return template.format_map(variables)
    except Exception:
        return _DEFAULT_TEMPLATE.format_map(variables)


# ---------------------------------------------------------------------------
# Plugin registration
# ---------------------------------------------------------------------------


def register(ctx) -> None:
    ctx.register_hook("post_api_request", _on_post_api_request)
    logger.debug("status-line: post_api_request hook registered")

    # Monkey-patch is applied lazily on first hook call because the
    # Discord platform adapter is deferred-loaded (not available at
    # plugin startup time in the gateway).
