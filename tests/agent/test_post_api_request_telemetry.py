"""The post-request receipt contains observations and safe response metadata."""

from types import SimpleNamespace as NS

import pytest

from hermes_cli import lifecycle
from run_agent import AIAgent


@pytest.mark.parametrize("observed", [True, False])
def test_post_api_request_preserves_reported_zero_and_omits_content(monkeypatch, tmp_path, observed):
    monkeypatch.setattr("agent.model_metadata.get_model_context_length", lambda *a, **kw: 128_000)
    calls = []

    def hook(name, **kwargs):
        if name == "post_api_request":
            calls.append(kwargs)
        return []

    monkeypatch.setattr(lifecycle, "has_hook", lambda name: name == "post_api_request")
    monkeypatch.setattr(lifecycle, "invoke_hook", hook)
    agent = AIAgent(
        model="requested", provider="custom", api_key="receipt-private-key", base_url="http://127.0.0.1:9/v1",
        api_mode="chat_completions", quiet_mode=True, enabled_toolsets=["file"],
        skip_context_files=True, skip_memory=True, skip_background_review=True, cwd=str(tmp_path),
    )
    monkeypatch.setattr(
        agent.client, "last_reference_metrics",
        lambda: [{"model": "advisor", "output": "advisor-private-answer"}], raising=False,
    )
    agent.base_url += "?access_token=url-private-key"
    usage = NS(
        prompt_tokens=30, completion_tokens=7,
        prompt_tokens_details=NS(cached_tokens=0, cache_write_tokens=2),
        completion_tokens_details=NS(reasoning_tokens=3),
    ) if observed else NS(prompt_tokens=None)
    response = NS(
        model="reported-model" if observed else None, usage=usage,
        choices=[NS(message=NS(content="assistant-private-answer", tool_calls=None), finish_reason="stop")],
    )

    def streamed(kwargs, on_first_delta, *, on_stream_options_rejected):
        on_first_delta()
        return response

    try:
        if observed:
            monkeypatch.setattr(agent, "_interruptible_streaming_api_call", streamed)
        else:
            agent._disable_streaming = True
            monkeypatch.setattr(agent, "_interruptible_api_call", lambda kwargs: response)
        result = agent.run_conversation("user-private-message", system_message="system-private-prompt")
    finally:
        agent.close()

    assert result["final_response"] == "assistant-private-answer"
    (receipt,) = calls
    assert receipt["model"] == "requested" and receipt["provider"] == "custom"
    assert receipt["response_model"] == ("reported-model" if observed else None)
    assert type(receipt["total_ms"]) is int and receipt["total_ms"] >= 0
    if observed:
        assert type(receipt["ttft_ms"]) is int and 0 <= receipt["ttft_ms"] <= receipt["total_ms"]
    else:
        assert receipt["ttft_ms"] is None
    assert receipt["input_tokens"] == (30 if observed else None)
    assert receipt["output_tokens"] == (7 if observed else None)
    assert receipt["cached_input_tokens"] == (0 if observed else None)
    assert receipt["cache_write_input_tokens"] == (2 if observed else None)
    assert receipt["reasoning_tokens"] == (3 if observed else None)
    assert receipt["fallback_used"] is False
    assert receipt["fallback_from_model"] is None
    assert receipt["error_kind"] is None
    assert receipt["moa_references"] == [{"model": "advisor", "output": None}]
    assert receipt["base_url"] == "http://127.0.0.1:9/v1"
    assert "-private-" not in repr(receipt)


@pytest.mark.parametrize("second_error", ["server_error", "invalid_response"])
def test_default_retries_emit_sanitized_attempts_under_one_logical_request(monkeypatch, tmp_path, second_error):
    monkeypatch.setattr("agent.model_metadata.get_model_context_length", lambda *a, **kw: 128_000)
    monkeypatch.setattr("agent.turn_api_error.interruptible_backoff_sleep", lambda *a, **kw: None)
    monkeypatch.setattr("agent.retry_utils.jittered_backoff", lambda *a, **kw: 0.0)
    events = {"pre_api_request": [], "post_api_request": []}
    order = []

    def hook(name, **kwargs):
        order.append(name)
        if name in events:
            events[name].append(kwargs)
        return []

    monkeypatch.setattr(lifecycle, "has_hook", lambda name: name in events or name == "api_request_error")
    monkeypatch.setattr(lifecycle, "invoke_hook", hook)
    agent = AIAgent(
        model="requested", provider="custom", api_key="receipt-private-key", base_url="http://127.0.0.1:9/v1",
        api_mode="chat_completions", quiet_mode=True, enabled_toolsets=["file"],
        skip_context_files=True, skip_memory=True, skip_background_review=True, cwd=str(tmp_path),
    )
    agent.base_url += "?token=url-private-key"
    agent._disable_streaming = True
    invalid_response = NS(choices=[], error=NS(message="provider-private-error"))
    responses = iter((429, 500 if second_error == "server_error" else invalid_response, None))

    class Rejection(Exception):
        def __init__(self, status_code):
            self.status_code = status_code
            super().__init__("provider-private-error echoed receipt-private-key")

    def respond(kwargs):
        response = next(responses)
        if isinstance(response, int):
            raise Rejection(response)
        if response is not None:
            return response
        return NS(model="reported", choices=[NS(message=NS(content="Success", tool_calls=None), finish_reason="stop")])

    monkeypatch.setattr(agent, "_interruptible_api_call", respond)
    try:
        assert agent.run_conversation("user-private-message")["final_response"] == "Success"
    finally:
        agent.close()

    post = events["post_api_request"]
    assert [receipt["error_kind"] for receipt in post] == ["rate_limit", second_error, None]
    assert [name for name in order if name in {"api_request_error", "post_api_request"}] == [
        "api_request_error", "post_api_request", "api_request_error", "post_api_request", "post_api_request",
    ]
    attempt_ids = [receipt["api_request_id"] for receipt in post]
    assert len(set(attempt_ids)) == 3
    assert [receipt["api_request_id"] for receipt in events["pre_api_request"]] == attempt_ids
    assert {receipt["logical_request_id"] for receipt in events["pre_api_request"] + post} == {attempt_ids[0]}
    assert post[0]["ended_at"] <= post[1]["started_at"] <= post[1]["ended_at"] <= post[2]["started_at"]
    assert all(receipt["base_url"] == "http://127.0.0.1:9/v1" for receipt in post)
    assert all(receipt["response_model"] is None and receipt["input_tokens"] is None for receipt in post[:2])
    assert "-private-" not in repr(post)


@pytest.mark.parametrize("finish_reason", ["content_filter", "stop"])
def test_post_api_request_records_http_200_policy_refusal(monkeypatch, tmp_path, finish_reason):
    monkeypatch.setattr("agent.model_metadata.get_model_context_length", lambda *a, **kw: 128_000)
    hooks = []
    observed_hooks = {"pre_api_request", "post_api_request"}

    def hook(name, **kwargs):
        if name in observed_hooks:
            hooks.append((name, kwargs))
        return []

    monkeypatch.setattr(lifecycle, "has_hook", lambda name: name in observed_hooks)
    monkeypatch.setattr(lifecycle, "invoke_hook", hook)
    agent = AIAgent(
        model="requested", provider="custom", api_key="receipt-private-key", base_url="http://127.0.0.1:9/v1",
        api_mode="chat_completions", quiet_mode=True, enabled_toolsets=["file"],
        skip_context_files=True, skip_memory=True, skip_background_review=True, cwd=str(tmp_path),
    )
    agent._disable_streaming = True
    agent.base_url += "?token=url-private-key"
    response = NS(
        model="reported", usage=NS(prompt_tokens=12, completion_tokens=3),
        choices=[NS(finish_reason=finish_reason, message=NS(content=None, tool_calls=None,
                                                           refusal="provider-private-refusal"))],
    )
    monkeypatch.setattr(agent, "_interruptible_api_call", lambda kwargs: response)
    try:
        result = agent.run_conversation("user-private-message")
    finally:
        agent.close()

    assert result["failure_reason"] == "content_policy_blocked"
    assert "provider-private-refusal" in result["final_response"]
    assert [name for name, _ in hooks] == ["pre_api_request", "post_api_request"]
    pre, post = (payload for _, payload in hooks)
    assert post["api_request_id"] == pre["api_request_id"]
    assert post["logical_request_id"] == pre["logical_request_id"]
    assert post["error_kind"] == "content_policy_blocked"
    assert post["finish_reason"] == "content_filter"
    assert post["input_tokens"] == 12
    assert post["base_url"] == "http://127.0.0.1:9/v1"
    assert "-private-" not in repr(post)
