"""Structured routes through the real turn loop and provider clients."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent.error_classifier import ClassifiedError, FailoverReason
from agent.turn_api_request import TurnModelError
from hermes_cli import lifecycle
from run_agent import AIAgent


@pytest.fixture
def route_server():
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if "model" not in payload:
                self.send_error(404)
                return
            calls.append((self.path, payload["model"], self.headers.get("Authorization"), self.headers.get("x-api-key")))
            model = payload["model"]
            status = {"busy": 429, "overloaded": 503, "timeout": 504}.get(model, 200)
            if model == "strict-stream" and "stream_options" in payload:
                status = 400
                body = {"error": {"message": "Unknown field stream_options (provider-private-value)"}}
            elif status != 200:
                body = {"error": {"message": "temporary failure"}}
            elif payload.get("stream") and self.path.endswith("/chat/completions"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                try:
                    if model == "stalled-stream":
                        # Keep the socket alive without delivering model chunks.
                        for _ in range(100):
                            self.wfile.write(b": ping\n\n")
                            time.sleep(0.02)
                        return
                    chunk = {
                        "id": "chatcmpl-1", "object": "chat.completion.chunk", "model": "served-chat",
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Chat reply"},
                                     "finish_reason": "stop"}],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            elif self.path.endswith("/messages"):
                body = {
                    "id": "msg_1", "type": "message", "role": "assistant", "model": "served-claude",
                    "content": [{"type": "text", "text": "Anthropic reply"}],
                    "stop_reason": "end_turn", "usage": {"input_tokens": 9, "output_tokens": 4},
                }
            else:
                body = {
                    "id": "chatcmpl-1", "object": "chat.completion", "created": 1,
                    "model": "served-chat", "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": None if model == "filtered" else "Chat reply"},
                        "finish_reason": "content_filter" if model == "filtered" else "stop",
                    }],
                }
            encoded = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", calls
        finally:
            server.shutdown()
            worker.join()


@pytest.fixture
def make_agent(tmp_path, monkeypatch, route_server):
    monkeypatch.setattr("agent.model_metadata.get_model_context_length", lambda *a, **kw: 128_000)
    agents = []
    url, _ = route_server

    def make(**kwargs):
        defaults = {"model": "default-model", "provider": "custom", "api_key": "default-key",
                    "base_url": url + "/v1", "api_mode": "chat_completions"}
        agent = AIAgent(
            quiet_mode=True, enabled_toolsets=["file"], skip_context_files=True, skip_memory=True,
            skip_background_review=True, cwd=str(tmp_path), **(defaults | kwargs),
        )
        agent._disable_streaming = True
        agents.append(agent)
        return agent

    yield make
    for agent in agents:
        agent.close()


def target(url, model, provider="openai_compatible", **kwargs):
    return {
        "model": model, "provider": provider,
        "base_url": url if provider == "anthropic" else url + "/v1", **kwargs,
    }


def test_hook_target_and_three_ordered_cross_provider_fallbacks(make_agent, route_server, monkeypatch, caplog):
    url, requests = route_server
    secret = "a-unique-test-route-credential"
    monkeypatch.setenv("OVERRIDE_TEST_KEY", secret)
    override = target(
        url, "busy", api_key_env="OVERRIDE_TEST_KEY",
        fallback_targets=[
            target(url, "overloaded", api_key_env="OVERRIDE_TEST_KEY"),
            target(url, "timeout", api_key_env="OVERRIDE_TEST_KEY"),
            target(url, "claude-override", "anthropic", api_key_env="OVERRIDE_TEST_KEY"),
        ],
    )
    receipts = []
    prepared = [{"model_override": override}]

    def hook(name, **kwargs):
        if name == "pre_llm_call":
            return prepared
        if name in {"pre_api_request", "api_request_error", "post_api_request"}:
            receipts.append((name, kwargs))
        return []

    monkeypatch.setattr(lifecycle, "has_hook", lambda name: True)
    monkeypatch.setattr(lifecycle, "invoke_hook", hook)
    agent = make_agent()
    result = agent.run_conversation("Prompt")
    assert result["final_response"] == "Anthropic reply"
    assert [call[:2] for call in requests] == [
        ("/v1/chat/completions", "busy"), ("/v1/chat/completions", "overloaded"),
        ("/v1/chat/completions", "timeout"), ("/v1/messages", "claude-override"),
    ]
    assert requests[0][2] == f"Bearer {secret}"
    assert requests[-1][3] == secret
    post = [kw for name, kw in receipts if name == "post_api_request"]
    assert [event["error_kind"] for event in post] == ["rate_limit", "overloaded", "server_error", None]
    assert len({event["api_request_id"] for event in post}) == 4
    assert len({event["logical_request_id"] for event in post}) == 1
    assert post[-1]["fallback_used"] is True
    assert post[-1]["fallback_from_model"] == "busy"
    assert post[-1]["model"] == "claude-override"
    assert post[-1]["response_model"] == "served-claude"
    assert post[-1]["provider"] == "anthropic"
    assert secret not in repr(receipts) + caplog.text
    assert agent.model == "default-model"
    prepared.clear()
    assert agent.run_conversation("Next prompt", conversation_history=result["messages"])["final_response"] == "Chat reply"
    assert requests[-1][1:] == ("default-model", "Bearer default-key", None)


@pytest.mark.parametrize(("status", "message", "expected"), [
    (400, "Content Exists Risk", "content_policy_blocked"),
    (400, "This model's maximum context length is 100 tokens.", "context_overflow"),
    (400, "Malformed request", "format_error"),
    (401, "Invalid API key", "auth"),
    (403, "Permanent authentication failure", "auth_permanent"),
])
def test_permanent_failures_raise_without_default_or_scoped_fallback(
    make_agent, route_server, monkeypatch, status, message, expected, caplog,
):
    url, _ = route_server
    secret = "credential-that-the-provider-echoes"
    monkeypatch.setenv("OVERRIDE_TEST_KEY", secret)
    configured = target(url, "blocked", api_key_env="OVERRIDE_TEST_KEY", fallback_targets=[target(url, "next")])
    agent = make_agent(model_override=configured)
    calls = []

    class Rejection(Exception):
        status_code = status

    def reject(kwargs):
        calls.append(kwargs["model"])
        raise Rejection(f"{message}: {secret}")

    if expected == "auth_permanent":
        # The classifier uses provider-specific auth state for this verdict.
        monkeypatch.setattr(
            "agent.turn_api_error.classify_api_error",
            lambda *a, **kw: ClassifiedError(FailoverReason.auth_permanent, status_code=status, retryable=False),
        )
    monkeypatch.setattr(agent, "_interruptible_api_call", reject)
    with pytest.raises(TurnModelError) as exc:
        agent.run_conversation("Prompt")
    assert exc.value.kind == expected
    assert calls == ["blocked"]
    assert agent.model == "default-model"
    assert secret not in str(exc.value) + caplog.text


def test_timeout_fallback_and_call_time_environment(make_agent, route_server, monkeypatch):
    url, _ = route_server
    agent = make_agent(model_override=target(
        url, "slow", api_key_env="OVERRIDE_TEST_KEY", max_latency_ms=125,
        fallback_targets=[target(url, "fast", api_key_env="OVERRIDE_TEST_KEY")],
    ))
    monkeypatch.setenv("OVERRIDE_TEST_KEY", "first-request-key")
    observed = []

    def respond(kwargs):
        observed.append((kwargs["model"], agent.api_key, kwargs.get("timeout")))
        if len(observed) == 1:
            monkeypatch.setenv("OVERRIDE_TEST_KEY", "rotated-request-key")
            raise TimeoutError("request timed out")
        return original(kwargs)

    original = agent._interruptible_api_call
    monkeypatch.setattr(agent, "_interruptible_api_call", respond)
    result = agent.run_conversation("Prompt")
    assert result["final_response"] == "Chat reply"
    assert observed[0] == ("slow", "first-request-key", 0.125)
    assert observed[1][:2] == ("fast", "rotated-request-key")


def test_invalid_hook_credential_reference_cannot_send_to_default(make_agent, route_server, monkeypatch):
    url, requests = route_server
    from providers.turn_model import InvalidModelOverride

    def prepare(name, **kwargs):
        if name == "pre_llm_call":
            return [{"model_override": target(url, "override", api_key_env="raw-invalid-key")}]
        return []

    monkeypatch.setattr(lifecycle, "invoke_hook", prepare)
    with pytest.raises(InvalidModelOverride, match="environment variable name") as exc:
        make_agent().run_conversation("Prompt")
    assert "raw-invalid-key" not in str(exc.value)
    assert requests == []



def test_provider_success_status_with_content_filter_is_terminal(make_agent, route_server, monkeypatch):
    url, requests = route_server
    monkeypatch.setenv("OVERRIDE_TEST_KEY", "test-key")
    agent = make_agent()
    configured = target(
        url, "filtered", api_key_env="OVERRIDE_TEST_KEY",
        fallback_targets=[target(url, "next", api_key_env="OVERRIDE_TEST_KEY")],
    )
    with pytest.raises(TurnModelError, match="content_policy_blocked"):
        agent.run_conversation("Prompt", model_override=configured)
    assert [call[1] for call in requests] == ["filtered"]
    assert agent.model == "default-model"


def test_model_targets_use_active_profile_credentials(make_agent, route_server, monkeypatch, tmp_path):
    from agent.secret_scope import set_multiplex_active, set_secret_scope, reset_secret_scope
    from gateway.run import _profile_runtime_scope

    url, requests = route_server
    a, b = tmp_path / "profile-a", tmp_path / "profile-b"
    for home, shared in ((a, "key-a"), (b, "key-b")):
        home.mkdir()
        (home / ".env").write_text(f"OVERRIDE_SHARED_KEY={shared}\n" + (
            "OVERRIDE_PROFILE_KEY=b-only\n" if home == b else ""
        ))
    monkeypatch.setenv("OVERRIDE_SHARED_KEY", "launcher-key")
    monkeypatch.delenv("OVERRIDE_PROFILE_KEY", raising=False)
    agents = {}
    set_multiplex_active(True)
    try:
        for home in (a, b, a):
            with _profile_runtime_scope(home, hydrate_secrets=False):
                if home not in agents:
                    agents[home] = make_agent()
                agent = agents[home]
                env = "OVERRIDE_PROFILE_KEY" if home == b else "OVERRIDE_SHARED_KEY"
                override = {"model": "scoped-model", "api_key_env": env}
                assert agent.run_conversation("Prompt", model_override=override)["final_response"] == "Chat reply"
                if home == b:
                    override["api_key_env"] = "OVERRIDE_SHARED_KEY"
                    assert agent.run_conversation("Shared key", model_override=override)["final_response"] == "Chat reply"

                    # Rotate the same target after activation, before the first request is built.
                    from agent.turn_api_request import TurnModelRoute
                    activate = TurnModelRoute.activate
                    token = None

                    def activate_then_rotate(route, agent, **kwargs):
                        nonlocal token
                        activate(route, agent, **kwargs)
                        if token is None:
                            token = set_secret_scope({"OVERRIDE_SHARED_KEY": "key-b-rotated"}, profile_home=b)

                    with monkeypatch.context() as patch:
                        patch.setattr(TurnModelRoute, "activate", activate_then_rotate)
                        try:
                            assert agent.run_conversation("Rotated key", model_override=override)["final_response"] == "Chat reply"
                        finally:
                            if token is not None:
                                reset_secret_scope(token)
    finally:
        set_multiplex_active(False)
    assert [call[2] for call in requests] == [
        "Bearer key-a", "Bearer b-only", "Bearer key-b", "Bearer key-b-rotated", "Bearer key-a",
    ]


@pytest.mark.parametrize("original_streak", [0, 1])
def test_stale_override_stream_does_not_block_fallback_or_default(
    make_agent, route_server, monkeypatch, original_streak,
):
    url, requests = route_server
    monkeypatch.setenv("HERMES_STREAM_STALE_GIVEUP", "1")
    agent = make_agent()
    agent._disable_streaming = False
    agent._consecutive_stale_streams = original_streak
    override = target(url, "stalled-stream", max_latency_ms=250, fallback_targets=[target(url, "healthy-stream")])
    assert agent.run_conversation("Prompt", model_override=override)["final_response"] == "Chat reply"
    assert agent._consecutive_stale_streams == original_streak
    monkeypatch.setenv("HERMES_STREAM_STALE_GIVEUP", str(original_streak + 1))
    assert agent.run_conversation("Next prompt")["final_response"] == "Chat reply"
    assert [call[1] for call in requests] == ["stalled-stream", "healthy-stream", "default-model"]


@pytest.mark.parametrize("scoped", [False, True])
def test_stream_options_retry_emits_failure_before_reopening_stream(make_agent, route_server, monkeypatch, scoped):
    url, requests = route_server
    monkeypatch.setenv("HERMES_STREAM_RETRIES", "0")
    pre, post = [], []
    monkeypatch.setattr(lifecycle, "has_hook", lambda name: name in {"pre_api_request", "post_api_request"})

    def hook(name, **payload):
        if name == "post_api_request":
            post.append((len(requests), payload))
        elif name == "pre_api_request":
            pre.append(payload)
        return []

    monkeypatch.setattr(lifecycle, "invoke_hook", hook)
    agent = make_agent(**({} if scoped else {"model": "strict-stream"}))
    agent._disable_streaming = False
    create_client = Mock(wraps=agent._create_request_openai_client)
    monkeypatch.setattr(agent, "_create_request_openai_client", create_client)
    override = target(url, "strict-stream", fallback_targets=[target(url, "unexpected-fallback")]) if scoped else None
    assert agent.run_conversation("user-private-prompt", model_override=override)["final_response"] == "Chat reply"
    create_client.assert_called_once()
    assert [call[1] for call in requests] == ["strict-stream", "strict-stream"]
    assert [request_count for request_count, _ in post] == [1, 2]
    failure, success = (payload for _, payload in post)
    assert failure["error_kind"] == "format_error"
    assert success["error_kind"] is None
    assert failure["api_request_id"] != success["api_request_id"]
    assert failure["logical_request_id"] == success["logical_request_id"]
    assert [receipt["api_request_id"] for receipt in pre] == [failure["api_request_id"], success["api_request_id"]]
    assert failure["ended_at"] <= success["started_at"]
    assert all(receipt["model"] == "strict-stream" for _, receipt in post)
    assert "-private-" not in repr(post)


@pytest.mark.parametrize("switch_in_callback", [False, True])
def test_stream_options_retry_aborts_after_route_switch(monkeypatch, switch_in_callback):
    from agent.chat_completion_helpers import _StreamingCall

    agent = SimpleNamespace(
        model="old-model", provider="custom", base_url="https://old.example/v1",
        api_mode="chat_completions", _interrupt_requested=False, _stream_options_unsupported=False,
        _create_request_openai_client=Mock(), _close_request_openai_client=Mock(),
    )
    error = ValueError("Unknown field stream_options")
    error.status_code = 400
    wire_models = []
    callbacks = []

    def on_rejected(route_switched):
        assert not route_switched()
        callbacks.append(True)
        if switch_in_callback:
            agent.model = "new-model"

    call = _StreamingCall(agent, {"model": agent.model}, None, on_stream_options_rejected=on_rejected)

    def request_stream(attempt_id):
        wire_models.append(agent.model)
        if len(wire_models) > 1:
            pytest.fail("Compatibility retry opened a stream after a route switch")
        raise error

    def run_monitored(deadline):
        call._call()
        if not switch_in_callback:
            agent._turn_model_route = SimpleNamespace(timeout=None)

    monkeypatch.setattr(call, "_resolve_stale_timeout", lambda: None)
    monkeypatch.setattr(call, "_run_monitored", run_monitored)
    monkeypatch.setattr(call, "_call_wire", request_stream)

    with pytest.raises(ValueError) as caught:
        call.run()

    assert caught.value is error
    assert wire_models == ["old-model"]
    assert callbacks == ([True] if switch_in_callback else [])
    assert agent._stream_options_unsupported is False


def test_stream_options_retry_aborts_at_worker_open_after_cached_model_switch(make_agent, monkeypatch):
    from agent.chat_completion_helpers import _StreamingCall

    agent = make_agent(model="strict-stream")
    error = ValueError("Unknown field stream_options")
    error.status_code = 400
    old_create = Mock(side_effect=error)
    new_create = Mock(side_effect=error)
    old_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=old_create)))
    new_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=new_create)))
    client_factory_threads = []

    def create_client(**kwargs):
        client_factory_threads.append(threading.current_thread())
        return old_client if agent.model == "strict-stream" else new_client

    close_client = Mock()
    monkeypatch.setattr(agent, "_create_request_openai_client", create_client)
    monkeypatch.setattr(agent, "_close_request_openai_client", close_client)
    open_stream = _StreamingCall._open_chat_stream
    callback = Mock()

    def open_after_switch(call, kwargs):
        if callback.called:
            agent.switch_model("new-model", "openrouter", api_key="new-key",
                               base_url=agent.base_url, api_mode="chat_completions")
        return open_stream(call, kwargs)

    monkeypatch.setattr(_StreamingCall, "_open_chat_stream", open_after_switch)
    call = _StreamingCall(agent, {"model": agent.model, "messages": []}, None,
                          on_stream_options_rejected=callback)
    with pytest.raises(ValueError) as caught:
        call.run()
    assert caught.value is error
    assert agent.model == "new-model"
    assert client_factory_threads == [threading.current_thread()]
    old_create.assert_called_once()
    new_create.assert_not_called()
    close_client.assert_called_once_with(old_client, reason="stream_error_cleanup")
    assert agent._stream_options_unsupported is False


@pytest.mark.parametrize("switch_on", ["post_api_request", "pre_api_request"])
def test_unsent_stream_options_retry_has_no_post_receipt(make_agent, route_server, monkeypatch, switch_on):
    url, requests = route_server
    agent = make_agent(model="strict-stream")
    agent._disable_streaming = False
    events = {"pre_api_request": [], "post_api_request": []}
    monkeypatch.setattr(lifecycle, "has_hook", lambda name: name in events)

    def hook(name, **payload):
        events[name].append(payload["api_request_id"])
        if name == switch_on and len(events[name]) == (1 if name == "post_api_request" else 2):
            agent.switch_model("new-model", "openrouter", api_key="new-key",
                               base_url=url + "/v1", api_mode="chat_completions")
        return []

    monkeypatch.setattr(lifecycle, "invoke_hook", hook)
    result = agent.run_conversation("Prompt")
    assert result["failed"]
    assert agent.model == "new-model"
    assert [request[1] for request in requests] == ["strict-stream"]
    pre, post = events["pre_api_request"], events["post_api_request"]
    assert len(pre) == (1 if switch_on == "post_api_request" else 2)
    assert post == pre[:1]


def test_late_stream_denial_after_override_restore_keeps_default_streaming(make_agent, route_server, monkeypatch):
    from agent.chat_completion_helpers import _StreamingCall

    url, requests = route_server
    agent = make_agent()
    agent._disable_streaming = False
    release = threading.Event()
    entered = threading.Event()
    finished = threading.Event()
    open_stream = _StreamingCall._open_chat_stream
    run_worker = _StreamingCall._run_call

    def open_or_deny(call, kwargs):
        if kwargs["model"] == "late-denial":
            entered.set()
            assert release.wait(5)
            raise RuntimeError("streaming not supported")
        return open_stream(call, kwargs)

    def track_worker(call, *args):
        try:
            run_worker(call, *args)
        finally:
            finished.set()

    monkeypatch.setattr(_StreamingCall, "_open_chat_stream", open_or_deny)
    monkeypatch.setattr(_StreamingCall, "_run_call", track_worker)
    try:
        with pytest.raises(TurnModelError, match="timeout"):
            agent.run_conversation("Prompt", model_override=target(url, "late-denial", max_latency_ms=2_000))
        assert entered.is_set()
        assert agent.model == "default-model"
    finally:
        release.set()
        assert finished.wait(5)

    assert agent._disable_streaming is False
    assert agent.run_conversation("Next prompt")["final_response"] == "Chat reply"
    assert [request[1] for request in requests] == ["default-model"]


@pytest.mark.parametrize("bedrock_default", [True, False])
def test_bedrock_override_restores_default_region_and_guardrail(make_agent, monkeypatch, bedrock_default):
    from agent import bedrock_adapter
    from hermes_constants import get_hermes_home

    east = "https://bedrock-runtime.us-east-1.amazonaws.com"
    default_guardrail = {"guardrailIdentifier": "east-guardrail", "guardrailVersion": "1",
                         "streamProcessingMode": "sync", "trace": "enabled"}
    override_guardrail = {"guardrailIdentifier": "west-guardrail", "guardrailVersion": "2",
                          "streamProcessingMode": "async", "trace": "disabled"}
    calls = []
    config = get_hermes_home() / "config.yaml"

    def configure_bedrock(region, guardrail):
        config.write_text(json.dumps({"bedrock": {"region": region, "guardrail": {
            "guardrail_identifier": guardrail["guardrailIdentifier"],
            "guardrail_version": guardrail["guardrailVersion"],
            "stream_processing_mode": guardrail["streamProcessingMode"],
            "trace": guardrail["trace"],
        }}}))

    def runtime_client(region):
        def converse(**kwargs):
            calls.append((region, kwargs["modelId"], kwargs.get("guardrailConfig")))
            return {"output": {"message": {"role": "assistant", "content": [{"text": "Bedrock reply"}]}},
                    "stopReason": "end_turn"}
        return SimpleNamespace(converse=converse)

    monkeypatch.setattr(bedrock_adapter, "_get_bedrock_runtime_client", runtime_client)
    configure_bedrock("us-east-1", default_guardrail)
    if bedrock_default:
        agent = make_agent(provider="bedrock", api_mode="bedrock_converse", base_url=east,
                           model="us.amazon.nova-lite-v1:0", api_key="aws-sdk")
    else:
        agent = make_agent()
    calls.clear()  # Ignore probes during agent construction.
    configure_bedrock("us-west-2", override_guardrail)
    override = {"provider": "bedrock", "api_mode": "bedrock_converse", "model": "us.amazon.nova-pro-v1:0"}
    assert agent.run_conversation("Prompt", model_override=override)["final_response"] == "Bedrock reply"
    assert calls == [("us-west-2", "us.amazon.nova-pro-v1:0", override_guardrail)]
    if bedrock_default:
        assert agent.run_conversation("Next prompt")["final_response"] == "Bedrock reply"
        assert calls[-1] == ("us-east-1", "us.amazon.nova-lite-v1:0", default_guardrail)
    else:
        assert not hasattr(agent, "_bedrock_region")
        assert not hasattr(agent, "_bedrock_guardrail_config")


def test_bedrock_stream_deadline_triggers_fallback_during_live_stream(make_agent, route_server, monkeypatch):
    from agent import bedrock_adapter

    release = threading.Event()
    stream_closed = threading.Event()
    deltas = []

    def events():
        # The stream makes progress before blocking. The stale watchdog has a much longer budget.
        try:
            yield {"contentBlockDelta": {"delta": {"text": "Bedrock partial"}}}
            release.wait(2)
            yield {"contentBlockDelta": {"delta": {"text": "Bedrock late delta"}}}
            yield {"messageStop": {"stopReason": "end_turn"}}
        finally:
            stream_closed.set()

    url, requests = route_server
    monkeypatch.setattr(bedrock_adapter, "_get_bedrock_runtime_client", lambda region: SimpleNamespace(
        converse_stream=lambda **kwargs: {"stream": events()},
    ))
    agent = make_agent()
    agent._disable_streaming = False
    agent.stream_delta_callback = deltas.append
    override = {"provider": "bedrock", "api_mode": "bedrock_converse",
                "model": "us.amazon.nova-pro-v1:0",
                "max_latency_ms": 250, "fallback_targets": [target(url, "healthy-stream")]}
    try:
        result = agent.run_conversation("Prompt", model_override=override)
    finally:
        release.set()
        assert stream_closed.wait(2)
    assert result["final_response"] == "Chat reply"
    assert [call[1] for call in requests] == ["healthy-stream"]
    assert "Bedrock late delta" not in "".join(delta for delta in deltas if delta)


@pytest.mark.parametrize("late_denial", [False, True])
def test_bedrock_iam_denial_keeps_default_route_streaming(make_agent, monkeypatch, late_denial):
    from botocore.exceptions import ClientError

    from agent import bedrock_adapter, chat_completion_helpers

    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    converse_calls = []
    denial = ClientError({"Error": {
        "Code": "AccessDeniedException",
        "Message": "User is not authorized to perform: bedrock:InvokeModelWithResponseStream",
    }}, "ConverseStream")
    default_model = "us.amazon.nova-lite-v1:0"

    def converse_stream(**kwargs):
        if kwargs["modelId"] != default_model:
            entered.set()
            if late_denial:
                assert release.wait(5)
            raise denial
        return {"stream": iter((
            {"contentBlockDelta": {"delta": {"text": "Default stream"}}},
            {"messageStop": {"stopReason": "end_turn"}},
        ))}

    def converse(**kwargs):
        converse_calls.append(kwargs["modelId"])
        return {"output": {"message": {"role": "assistant", "content": [{"text": "Non-streaming"}]}},
                "stopReason": "end_turn"}

    original_worker = chat_completion_helpers._BedrockStream._worker

    def track_worker(stream):
        try:
            original_worker(stream)
        finally:
            finished.set()

    monkeypatch.setattr(chat_completion_helpers._BedrockStream, "_worker", track_worker)
    monkeypatch.setattr(bedrock_adapter, "_get_bedrock_runtime_client", lambda region: SimpleNamespace(
        converse=converse, converse_stream=converse_stream,
    ))
    agent = make_agent(provider="bedrock", api_mode="bedrock_converse", model=default_model,
                       base_url="https://bedrock-runtime.us-east-1.amazonaws.com", api_key="aws-sdk")
    agent._disable_streaming = False
    converse_calls.clear()  # Exclude the constructor's context-length probe.
    override_model = "us.amazon.nova-pro-v1:0"
    override = {"provider": "bedrock", "api_mode": "bedrock_converse",
                "model": override_model, "max_latency_ms": 250 if late_denial else 2000}
    try:
        if late_denial:
            with pytest.raises(TurnModelError, match="timeout"):
                agent.run_conversation("Prompt", model_override=override)
        else:
            assert agent.run_conversation("Prompt", model_override=override)["final_response"] == "Non-streaming"
        assert entered.is_set()
        assert agent.model == default_model
    finally:
        release.set()
        assert finished.wait(5)
    expected = [] if late_denial else [override_model]
    assert converse_calls == expected
    assert agent._disable_streaming is False
    assert agent.run_conversation("Next prompt")["final_response"] == "Default stream"
    assert converse_calls == expected


def test_bedrock_poll_rejects_late_result_from_already_finished_worker(make_agent, monkeypatch):
    from agent import chat_completion_helpers as helpers

    agent = make_agent()
    agent._turn_model_route = SimpleNamespace(timeout=0.25)
    stream = helpers._BedrockStream(agent, {"modelId": "test-model"}, None)
    now = 0.0

    def finish():
        nonlocal now
        now = 0.3
        stream.result["response"] = object()

    class JoinedThread(threading.Thread):
        def start(self):
            super().start()
            self.join()

    monkeypatch.setattr(stream, "_worker", finish)
    monkeypatch.setattr(helpers, "threading", SimpleNamespace(Thread=JoinedThread))
    monkeypatch.setattr(helpers, "time", SimpleNamespace(monotonic=lambda: now))

    with pytest.raises(TimeoutError, match="latency budget"):
        stream._poll()
    assert stream.cancelled.is_set()
