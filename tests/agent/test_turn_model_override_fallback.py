"""Structured routes through the real turn loop and provider clients."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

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
            if status != 200:
                body = {"error": {"message": "temporary failure"}}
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
        agent = AIAgent(
            model="default-model", provider="custom", api_key="default-key", base_url=url + "/v1",
            api_mode="chat_completions", quiet_mode=True, enabled_toolsets=["file"],
            skip_context_files=True, skip_memory=True, skip_background_review=True, cwd=str(tmp_path), **kwargs,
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
