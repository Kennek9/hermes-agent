"""Regression coverage for cancellation on the Bedrock streaming path.

Companion to the OpenAI/Anthropic streaming post-worker guard. The Bedrock
Converse stream callback (bedrock_adapter.stream_converse_with_callbacks) breaks
out of its event loop on interrupt and returns a PARTIAL response WITHOUT
raising. The worker thread then sets result["response"] and exits cleanly with
agent._interrupt_requested still True. Without a post-worker re-check in the
poll loop, interruptible_streaming_api_call would return that partial response
and silently swallow the /stop signal.
"""
import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent import chat_completion_helpers as cch


class _FakeAgent:
    api_mode = "bedrock_converse"
    _interrupt_requested = False  # not interrupted at entry (passes pre-flight)
    _disable_streaming = False
    reasoning_callback = None
    stream_delta_callback = None
    # Real AIAgent always carries these; the streaming stale-timeout derivation
    # (chat_completion_helpers._derive_stream_stale_timeout) reads them.
    provider = "bedrock"
    model = "anthropic.claude-3-sonnet-20240229-v1:0"
    _consecutive_stale_streams = 0

    def _has_stream_consumers(self):
        return False

    def _buffer_status(self, *a, **k):
        pass

    def _claim_stream_writer(self):
        return 1

    def _fire_stream_delta(self, text):
        pass

    def _fire_tool_gen_started(self, name):
        pass

    def _fire_reasoning_delta(self, text):
        pass

    def _safe_print(self, *a, **k):
        pass


def test_bedrock_stream_interrupt_not_swallowed_post_worker():
    """A /stop arriving MID-stream: the pre-flight check (top of function) has
    already passed, the worker's stream callback breaks and returns a partial
    response WITHOUT raising, leaving _interrupt_requested True. The post-worker
    re-check must raise InterruptedError instead of returning the partial."""
    agent = _FakeAgent()

    partial = SimpleNamespace(choices=[], usage=None, stop_reason="interrupted")

    # Simulate the real adapter: on interrupt it breaks out and returns a
    # partial response WITHOUT raising. Flip the interrupt flag here to model
    # /stop arriving mid-stream (after the pre-flight check, during the worker).
    def _fake_stream(*args, **kwargs):
        agent._interrupt_requested = True
        return partial

    fake_client = SimpleNamespace(converse_stream=lambda **kw: {"stream": []})

    with patch("agent.bedrock_adapter._get_bedrock_runtime_client", return_value=fake_client), \
         patch("agent.bedrock_adapter.stream_converse_with_callbacks", side_effect=_fake_stream), \
         patch("agent.bedrock_adapter.normalize_converse_response", side_effect=lambda r: r), \
         patch("agent.bedrock_adapter.is_stale_connection_error", return_value=False), \
         patch("agent.bedrock_adapter.is_streaming_access_denied_error", return_value=False), \
         patch("agent.bedrock_adapter.invalidate_runtime_client", lambda *a, **k: None), \
         patch.object(cch, "_record_interrupted_provider_wait") as record_wait:
        api_kwargs = {"__bedrock_region__": "us-east-1", "__bedrock_converse__": True}
        with pytest.raises(InterruptedError):
            cch.interruptible_streaming_api_call(agent, api_kwargs)

    record_wait.assert_called_once()
    assert record_wait.call_args.kwargs["response_started"] is False


def test_bedrock_stream_returns_normally_when_not_interrupted():
    """Sanity: with no interrupt, the same path returns the response (guard
    must not fire spuriously)."""
    agent = _FakeAgent()
    agent._interrupt_requested = False

    resp = SimpleNamespace(choices=[], usage=None, stop_reason="end_turn")

    class ProviderStream:
        def __init__(self):
            self.closed = False

        def __iter__(self):
            return iter(())

        def close(self):
            self.closed = True

    provider_stream = ProviderStream()
    fake_client = SimpleNamespace(
        converse_stream=lambda **kw: {"stream": provider_stream}
    )

    with patch("agent.bedrock_adapter._get_bedrock_runtime_client", return_value=fake_client), \
         patch("agent.bedrock_adapter.stream_converse_with_callbacks", return_value=resp), \
         patch("agent.bedrock_adapter.normalize_converse_response", side_effect=lambda r: r), \
         patch("agent.bedrock_adapter.is_stale_connection_error", return_value=False), \
         patch("agent.bedrock_adapter.is_streaming_access_denied_error", return_value=False), \
         patch("agent.bedrock_adapter.invalidate_runtime_client", lambda *a, **k: None):
        api_kwargs = {"__bedrock_region__": "us-east-1", "__bedrock_converse__": True}
        out = cch.interruptible_streaming_api_call(agent, api_kwargs)
        assert out is resp
        assert provider_stream.closed is True


def test_bedrock_late_cache_point_rejection_does_not_reopen_stream(monkeypatch):
    from agent import bedrock_adapter

    agent = _FakeAgent()
    agent._turn_model_route = SimpleNamespace(timeout=2.0)
    release_rejection = threading.Event()
    calls = []

    def converse_stream(**kwargs):
        calls.append(threading.current_thread())
        if len(calls) == 1:
            assert release_rejection.wait(timeout=5)
            raise RuntimeError("#/toolConfig/tools/1: extraneous key [cachePoint] is not permitted")
        return {"stream": []}

    client = SimpleNamespace(converse_stream=converse_stream)
    monkeypatch.setattr(bedrock_adapter, "_get_bedrock_runtime_client", lambda region: client)
    monkeypatch.setattr(bedrock_adapter, "_CACHE_POINT_REJECTIONS", {})
    api_kwargs = {
        "modelId": agent.model,
        "toolConfig": {"tools": [{"cachePoint": {"type": "default"}}]},
    }

    try:
        with pytest.raises(TimeoutError, match="latency budget"):
            cch.interruptible_streaming_api_call(agent, api_kwargs)
    finally:
        release_rejection.set()
        if calls:
            calls[0].join(timeout=5)

    assert len(calls) == 1
    assert not calls[0].is_alive()


def test_bedrock_cache_point_retry_checks_deadline_before_poll_cancels(monkeypatch):
    from agent import bedrock_adapter

    now = 0.0
    calls = []
    rejection = RuntimeError("#/toolConfig/tools/1: extraneous key [cachePoint] is not permitted")

    def converse_stream(**kwargs):
        nonlocal now
        calls.append(kwargs)
        now = 1.0
        raise rejection

    client = SimpleNamespace(converse_stream=converse_stream)
    monkeypatch.setattr(bedrock_adapter, "_get_bedrock_runtime_client", lambda region: client)
    monkeypatch.setattr(bedrock_adapter, "_CACHE_POINT_REJECTIONS", {})
    api_kwargs = {
        "modelId": _FakeAgent.model,
        "toolConfig": {"tools": [{"cachePoint": {"type": "default"}}]},
    }
    stream = cch._BedrockStream(_FakeAgent(), api_kwargs, None)
    stream.deadline = 1.0
    monkeypatch.setattr(cch, "time", SimpleNamespace(monotonic=lambda: now))

    with pytest.raises(TimeoutError, match="latency budget") as caught:
        stream._open_stream(api_kwargs)
    assert caught.value.__cause__ is rejection
    assert len(calls) == 1
    assert not stream.cancelled.is_set()
