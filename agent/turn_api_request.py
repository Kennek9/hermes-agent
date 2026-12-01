"""Per-attempt request assembly for the conversation turn's retry loop: re-apply the
reasoning echo pad and prompt-cache decoration for the CURRENT provider (a fallback may
differ from the primary), build ``api_kwargs``, run the surrogate/ASCII chokepoints, Codex
preflight, OpenRouter cache bypass, Copilot ``x-initiator``, the LLM request middleware,
the ``pre_api_request`` hook and the debug dump. Nothing here imports
``agent.conversation_loop`` at module level.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any

from agent.message_sanitization import sanitize_outbound_kwargs, strip_images_for_rejecting_model
from agent.secret_scope import UnscopedSecretError
from utils import env_var_enabled

logger = logging.getLogger("agent.conversation_loop")


@dataclass
class ApiRequestBuild:
    """Always ``action == "fallthrough"``; the fields are the request-local values the caller
    rebinds for the attempt."""

    action: str
    api_messages: Any
    _moa_prepared_request: Any
    tools_for_api: Any
    api_kwargs: Any
    _original_api_kwargs: Any
    _llm_middleware_trace: Any


def _set_extra_header(api_kwargs: Any, key: str, value: str) -> None:
    """Copy-on-write header set (the dict may be shared with the transport's defaults)."""
    _xh = dict(api_kwargs.get("extra_headers") or {})
    _xh[key] = value
    api_kwargs["extra_headers"] = _xh


def _fire_pre_api_request_hook(
    agent: Any, api_kwargs: Any, api_messages: Any, _llm_middleware_trace: Any, *, messages: Any,
    original_user_message: Any, approx_tokens: Any, total_chars: Any, retry_count: Any,
    api_call_count: Any, api_request_id: Any, logical_request_id: Any, api_start_time: Any, effective_task_id: Any,
    turn_id: Any,
) -> None:
    from agent.conversation_loop import _system_prompt_for_hooks

    try:
        from hermes_cli.lifecycle import has_hook, invoke_hook as _invoke_hook
        if has_hook("pre_api_request"):
            request_messages = api_kwargs.get("messages")
            if not isinstance(request_messages, list):
                request_messages = api_kwargs.get("input")
            if not isinstance(request_messages, list):
                request_messages = api_messages
            # Shallow copies: plugins may retain the lists; deepcopy is costly.
            # ``request_messages``/``conversation_history`` are raw langfuse passthroughs.
            # Anthropic (``system``) and Responses/Codex (``instructions``) move the system
            # prompt out of messages; pass it for observability.
            _invoke_hook(
                "pre_api_request",
                task_id=effective_task_id,
                turn_id=turn_id,
                api_request_id=api_request_id,
                logical_request_id=logical_request_id,
                session_id=agent.session_id or "",
                user_message=original_user_message,
                conversation_history=list(messages),
                platform=agent.platform or "",
                model=agent.model,
                provider=agent.provider,
                base_url=agent.base_url,
                api_mode=agent.api_mode,
                api_call_count=api_call_count,
                retry_count=retry_count,
                request_messages=list(request_messages) if isinstance(request_messages, list) else [],
                system_prompt=_system_prompt_for_hooks(api_kwargs, request_messages),
                message_count=len(api_messages),
                tool_count=len(agent.tools or []),
                approx_input_tokens=approx_tokens,
                request_char_count=total_chars,
                max_tokens=agent.max_tokens,
                started_at=api_start_time,
                middleware_trace=list(_llm_middleware_trace),
                request=agent._api_request_payload_for_hook(api_kwargs),
            )
    except Exception:
        pass


def build_api_request(
    agent: Any, *, api_messages: Any, _moa_prepared_request: Any, tools_for_api: Any,
    system_message: Any, messages: Any, original_user_message: Any, approx_tokens: Any,
    total_chars: Any, retry_count: Any, api_call_count: Any, api_request_id: Any,
    logical_request_id: Any, api_start_time: Any, effective_task_id: Any, turn_id: Any,
) -> ApiRequestBuild:
    """Assemble the attempt's request in the original order (every mutation happens BEFORE
    middleware/hooks/debug dumps observe the payload)."""
    from agent.conversation_loop import (
        _moa_client_consumes_prepared_request, _redecorate_prompt_cache_for_provider,
    )

    route = getattr(agent, "_turn_model_route", None)
    agent._reset_stream_delivery_tracking()
    agent._last_api_first_token_at = None
    agent._last_api_started_tick = agent._last_api_finished_tick = None
    agent._last_api_requested_model = None
    # Per-attempt first-chunk timestamp so a stale value never leaks into post_api_request.
    agent._last_api_first_chunk_at = None
    if route is not None:
        route.refresh_credential(agent)
    # api_messages was built for the primary; a fallback (DeepSeek / Kimi / MiMo) may
    # require reasoning_content — re-apply the echo-back pad (idempotent) and re-render
    # the prompt-cache decoration for the current provider.
    agent._reapply_reasoning_echo_for_provider(api_messages)
    api_messages, _moa_prepared_request, tools_for_api = (
        _redecorate_prompt_cache_for_provider(
            agent, api_messages, system_message=system_message, moa_prepared=_moa_prepared_request,
            tools_for_api=tools_for_api,
        )
    )
    # A model that rejected image content gets text only; history keeps the images.
    strip_images_for_rejecting_model(agent, api_messages)
    if tools_for_api == agent.tools:
        api_kwargs = agent._build_api_kwargs(api_messages)
    else:
        api_kwargs = agent._build_api_kwargs(api_messages, tools_for_api=tools_for_api)
    qa_limit = getattr(agent, "_turn_qa_limit", None)
    if type(qa_limit) is int and api_call_count >= qa_limit and api_kwargs.get("tools"):
        # Preserve the provider's static tool-schema prefix on the synthesis round.
        api_kwargs["tool_choice"] = "none"
    # Messages were scrubbed above; this walk covers the rest of the payload (tool descriptions,
    # extra_body, kwargs strings) — see sanitize_outbound_kwargs for the #50959 rationale.
    sanitize_outbound_kwargs(agent, api_kwargs)
    if route is not None and route.timeout is not None and agent.api_mode != "bedrock_converse":
        timeout = api_kwargs.get("timeout")
        api_kwargs["timeout"] = min(timeout, route.timeout) if isinstance(timeout, (int, float)) else route.timeout
    if agent.api_mode == "codex_responses":
        api_kwargs = agent._get_transport().preflight_kwargs(
            api_kwargs, allow_stream=False, is_github_responses=agent._is_copilot_url(),
            sanitize_harmony_tokens=agent._is_codex_backend(),
        )
    # OpenRouter caching replays identical responses, even empty ones; an empty-response
    # retry must bypass the cache.
    if agent._empty_content_retries > 0 and agent._is_openrouter_url():
        _set_extra_header(api_kwargs, "X-OpenRouter-Cache", "false")
    # Copilot x-initiator: first call of a user turn is "user" (billed premium);
    # tool-loop follow-ups keep the default "agent".
    if getattr(agent, "_is_user_initiated_turn", False) and agent._is_copilot_url():
        _set_extra_header(api_kwargs, "x-initiator", "user")
        agent._is_user_initiated_turn = False
    try:
        from hermes_cli.middleware import apply_llm_request_middleware

        _llm_request_mw = apply_llm_request_middleware(
            api_kwargs, task_id=effective_task_id, turn_id=turn_id, api_request_id=api_request_id,
            session_id=agent.session_id or "", platform=agent.platform or "", model=agent.model,
            provider=agent.provider, base_url=agent.base_url, api_mode=agent.api_mode,
            api_call_count=api_call_count,
        )
        api_kwargs = _llm_request_mw.payload
        _original_api_kwargs = _llm_request_mw.original_payload
        _llm_middleware_trace = _llm_request_mw.trace
    except Exception:
        _original_api_kwargs = dict(api_kwargs)
        _llm_middleware_trace = []

    agent._last_api_requested_model = api_kwargs.get("model")
    _fire_pre_api_request_hook(
        agent, api_kwargs, api_messages, _llm_middleware_trace, messages=messages,
        original_user_message=original_user_message, approx_tokens=approx_tokens,
        total_chars=total_chars, retry_count=retry_count, api_call_count=api_call_count,
        api_request_id=api_request_id, logical_request_id=logical_request_id, api_start_time=api_start_time,
        effective_task_id=effective_task_id, turn_id=turn_id,
    )

    if env_var_enabled("HERMES_DUMP_REQUESTS"):
        agent._dump_api_request_debug(api_kwargs, reason="preflight")

    # Private to the in-process MoA facade; added after middleware/hooks/debug dumps so
    # none serializes it into the provider payload. Re-read the live client:
    # rotation/fallback/cleanup rebuild agent.client between attempts; a native OpenAI
    # client rejects this key (TypeError).
    if _moa_prepared_request is not None and agent.provider == "moa":
        if _moa_client_consumes_prepared_request(agent.client):
            api_kwargs["_moa_prepared_request"] = _moa_prepared_request
        else:
            logger.warning(
                "MoA client replaced mid-turn (client=%s); sending the "
                "prepared prompt without the MoA handshake",
                type(agent.client).__name__,
            )
    return ApiRequestBuild(
        "fallthrough", api_messages, _moa_prepared_request, tools_for_api, api_kwargs,
        _original_api_kwargs, _llm_middleware_trace,
    )


class TurnModelError(ValueError):
    """A provider failure with a safe, structured reason and no response body."""

    def __init__(self, kind, status_code=None):
        self.kind = kind
        self.status_code = status_code
        super().__init__(f"Model override request failed ({kind})")


class TurnModelRoute:
    """Borrow the agent's request machinery for an ordered, turn-local route."""

    def __init__(self, agent, targets):
        from agent.agent_runtime_helpers import _MISSING, _snapshot_switch_state

        self.targets = iter(targets)
        self.target = next(self.targets)
        self.fallback_from_model = None
        self.defaults = _snapshot_switch_state(agent)
        for name in (
            "reasoning_config", "request_overrides", "_use_prompt_caching", "_use_native_cache_layout",
            "_turn_qa_effort", "_turn_qa_model", "_reasoning_effort_rejected", "_reasoning_disable_rejected",
            "_stream_options_unsupported", "_disable_streaming",
            "_consecutive_stale_streams", "_bedrock_region", "_bedrock_guardrail_config",
        ):
            self.defaults[name] = getattr(agent, name, _MISSING)
        cc = agent.context_compressor
        self.compressor = {name: getattr(cc, name) for name in (
            "model", "context_length", "base_url", "api_key", "provider", "api_mode",
        )}

    @property
    def timeout(self):
        value = self.target.max_latency_ms
        return value / 1000 if value is not None else None

    def activate(self, agent, *, key=None):
        from agent.agent_runtime_helpers import (
            _apply_switched_provider_request_overrides, _build_switched_client,
            _resolve_switch_destination,
        )
        from agent.model_metadata import get_model_context_length
        from hermes_constants import parse_reasoning_effort, resolve_reasoning_config
        from hermes_cli.config import load_config
        from agent.turn_context import _publish_runtime_main

        try:
            if key is None:
                key = self.target.credential()
                # Stale streams count against the active target, including after a fallback.
                agent._consecutive_stale_streams = 0
                agent._disable_streaming = self.defaults["_disable_streaming"] is True
            provider, url, mode, credential = self.target.resolve(self.defaults, key)
            model = self.target.model
            mode, url, caps = _resolve_switch_destination(agent, model, provider, url, mode, None, agent.provider, provider)
            if mode == "codex_app_server" or not url:
                raise ValueError("Unsupported per-request provider route")
            self._retire_clients(agent)
            agent.model, agent.provider, agent.requested_provider = model, provider, provider
            agent.base_url, agent.api_mode, agent.api_key = url, mode, credential
            agent.runtime_capabilities, agent._config_context_length = caps, None
            agent._transport_cache.clear()
            agent._credential_pool = agent._credential_pool_entry_id = None
            agent._reasoning_echo_flag = agent._read_reasoning_echo_from_config()
            agent._turn_qa_model = agent._turn_qa_effort = None
            agent._reasoning_effort_rejected = agent._reasoning_disable_rejected = False
            agent._stream_options_unsupported = False
            agent.reasoning_config = (
                parse_reasoning_effort(self.target.reasoning_effort)
                if self.target.reasoning_effort is not None else resolve_reasoning_config(load_config(), model)
            )
            _build_switched_client(agent, provider, credential, url, mode, provider)
            _apply_switched_provider_request_overrides(agent, provider)
            agent._use_prompt_caching, agent._use_native_cache_layout = agent._anthropic_prompt_cache_policy(
                provider=provider, base_url=url, api_mode=mode, model=model,
            )
            context_length = get_model_context_length(model, base_url=url, provider=provider)
            agent.context_compressor.update_model(
                model=model, context_length=context_length, base_url=url,
                api_key=credential, provider=provider, api_mode=mode,
            )
            _publish_runtime_main(agent)
        except Exception:
            raise TurnModelError("route_configuration") from None

    def refresh_credential(self, agent):
        if self.target.api_key_env is None:
            return
        try:
            key = self.target.credential()
        except (ValueError, UnscopedSecretError):
            raise TurnModelError("route_configuration") from None
        if key != agent.api_key:
            self.activate(agent, key=key)

    def advance(self, agent, classified):
        from agent.error_classifier import FailoverReason as Reason

        if classified.status_code == 400 or classified.reason not in {
            Reason.rate_limit, Reason.upstream_rate_limit, Reason.overloaded,
            Reason.server_error, Reason.timeout, Reason.upstream_blocked,
        }:
            return False
        target = next(self.targets, None)
        if target is None:
            return False
        self.fallback_from_model = self.fallback_from_model or agent.model
        self.target = target
        self.activate(agent)
        return True

    def _retire_clients(self, agent):
        for name in ("client", "_anthropic_client"):
            client = getattr(agent, name, None)
            if client is not None and client is not self.defaults[name]:
                agent._force_close_tcp_sockets(client)
                setattr(agent, name, None)
        agent._close_cached_request_openai_client(reason="turn_model_override")
        agent._close_cached_request_anthropic_client(reason="turn_model_override")

    def restore(self, agent):
        from agent.agent_runtime_helpers import _MISSING, _restore_switch_snapshot
        from agent.turn_context import _publish_runtime_main

        self._retire_clients(agent)
        for name, value in self.defaults.items():
            if value is _MISSING:
                vars(agent).pop(name, None)
        _restore_switch_snapshot(agent, self.defaults)
        agent._transport_cache.clear()
        agent.context_compressor.update_model(**self.compressor)
        agent._turn_model_route = None
        _publish_runtime_main(agent)
