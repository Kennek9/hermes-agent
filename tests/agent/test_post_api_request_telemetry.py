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

    def streamed(kwargs, on_first_delta):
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
