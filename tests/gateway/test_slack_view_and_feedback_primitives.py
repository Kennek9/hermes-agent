"""Native Slack submission and feedback dispatch through the Bolt listener registry."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, call

import pytest
from slack_bolt.async_app import AsyncApp
from slack_bolt.authorization import AuthorizeResult
from slack_bolt.request.async_request import AsyncBoltRequest

from gateway.config import PlatformConfig
from gateway.run import GatewayRunner
from hermes_cli import plugins
from plugins.platforms.slack.adapter import SlackAdapter


@pytest.fixture
def slack(tmp_path, monkeypatch):
    manager = plugins.PluginManager(scope_key=str(tmp_path))
    monkeypatch.setattr(plugins, "get_plugin_manager", lambda: manager)
    ctx = plugins.PluginContext(plugins.PluginManifest(name="test-listener", source="user"), manager)
    client = SimpleNamespace(
        chat_postMessage=AsyncMock(return_value={"ok": True, "ts": "1000.1"}),
        chat_stopStream=AsyncMock(return_value={"ok": True}),
        chat_update=AsyncMock(return_value={"ok": True}),
    )

    async def authorize(enterprise_id, team_id):
        return AuthorizeResult(enterprise_id=enterprise_id, team_id=team_id, bot_token="test", bot_user_id="UBOT")

    adapter = SlackAdapter(PlatformConfig(enabled=True))
    adapter._app = AsyncApp(authorize=authorize, process_before_response=True)
    adapter._team_clients = {"TKNOWN": client}
    adapter._channel_team = {"CCHAN": "TKNOWN"}
    adapter.set_authorization_check(lambda user, chat_type, channel: user == "UALLOWED")
    return adapter, ctx, client


async def dispatch(adapter, body):
    return await adapter._app.async_dispatch(AsyncBoltRequest(body=body, mode="socket_mode"))


@pytest.mark.asyncio
@pytest.mark.parametrize(("installed_team", "expected_team"), [(None, "TKNOWN"), ("TCONNECTED", "TCONNECTED"), ("TUNKNOWN", None)])
async def test_modal_submissions_receive_the_exact_client_and_ack(slack, monkeypatch, installed_team, expected_team):
    adapter, ctx, _ = slack
    seen = []
    authorization_teams = []
    adapter._team_clients["TCONNECTED"] = SimpleNamespace()
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config = SimpleNamespace(multiplex_profiles=False)

    def authorize(source):
        authorization_teams.append(source.scope_id)
        return source.user_id == "UALLOWED"

    monkeypatch.setattr(runner, "_is_user_authorized", authorize)
    adapter.set_authorization_check(runner._make_adapter_auth_check(adapter.platform))

    async def handle(ack, body, view, *, client):
        seen.append((body, view, client))
        await ack(response_action="errors", errors={"name": "Required"})

    handle_registration = ctx.register_slack_view_handler("demo-modal", handle)
    adapter._register_bolt_handlers()
    adapter.rewire_plugin_handlers()
    view = {"id": "V1", "type": "modal", "callback_id": "demo-modal", "state": {"values": {}}}
    if installed_team is not None:
        view["app_installed_team_id"] = installed_team
    body = {"type": "view_submission", "team": {"id": "TKNOWN"}, "user": {"id": "UALLOWED"}, "view": view}
    result = await dispatch(adapter, body)
    assert result.status == 200
    if expected_team is None:
        assert seen == authorization_teams == []
        return

    assert "Required" in result.body
    assert seen == [(body, view, adapter._team_clients[expected_team])]
    assert (await dispatch(adapter, {**body, "user": {"id": "UOTHER"}})).status == 200
    assert authorization_teams == [expected_team, expected_team]
    assert (await dispatch(adapter, {**body, "type": "view_closed"})).status == 404
    handle_registration.dispose()
    assert (await dispatch(adapter, body)).status == 200
    assert len(seen) == 1


@pytest.mark.asyncio
async def test_plugin_thread_status_sends_localized_display_and_clear_through_assistant_api(slack, monkeypatch):
    adapter, _, client = slack
    monkeypatch.setattr("plugins.platforms.slack.adapter._AGENT_SESSIONS_SUPPORTED", True)
    client.assistant_threads_setStatus = AsyncMock(return_value={"ok": True})
    client.agents_sessions_setStatus = AsyncMock(return_value={"ok": True})

    for status in ("正在检索相关文档与频道记录...", "", "processing"):
        assert await adapter.set_plugin_thread_status("TKNOWN", "CCHAN", "1000.1", status)
    assert client.assistant_threads_setStatus.await_args_list == [
        call(channel_id="CCHAN", thread_ts="1000.1", status=status)
        for status in ("正在检索相关文档与频道记录...", "", "processing")
    ]
    client.agents_sessions_setStatus.assert_not_awaited()
    assert not await adapter.set_plugin_thread_status("TKNOWN", "CCHAN", "1000.1", "", lifecycle=True)
    assert await adapter.set_plugin_thread_status("TKNOWN", "CCHAN", "1000.1", "processing", lifecycle=True)
    client.agents_sessions_setStatus.assert_awaited_once_with(channel_id="CCHAN", thread_ts="1000.1", status="processing")


@pytest.mark.asyncio
async def test_feedback_only_for_terminal_delivery_and_legacy_actions_still_dispatch(slack):
    adapter, ctx, client = slack
    feedback, legacy = [], []

    async def vote(ack, body, action, *, client):
        feedback.append((action["value"], client))
        await ack()

    async def old_action(ack, body, action):
        legacy.append(action)
        await ack()

    ctx.register_slack_action_handler("hermes_turn_feedback", vote)
    ctx.register_slack_action_handler("legacy-action", old_action)
    adapter._register_bolt_handlers()

    md = {"slack_team_id": "TKNOWN"}
    assert (await adapter.send("CCHAN", "Default reply", metadata=md)).success
    assert "feedback_buttons" not in repr(client.chat_postMessage.await_args.kwargs)
    assert (await adapter.send("CCHAN", "Final reply", metadata={**md, "feedback_buttons": True})).success
    blocks = client.chat_postMessage.await_args.kwargs["blocks"]
    assert blocks[-1]["type"] == "context_actions"
    button = blocks[-1]["elements"][0]
    assert button["type"] == "feedback_buttons"
    assert button["positive_button"]["text"]["text"] == "👍"
    assert button["negative_button"]["text"]["text"] == "👎"
    assert "Final reply" in repr(blocks[:-1])

    action = {"type": "feedback_buttons", "action_id": button["action_id"], "value": button["negative_button"]["value"]}
    body = {
        "type": "block_actions", "team": {"id": "TKNOWN"}, "channel": {"id": "CCHAN"},
        "user": {"id": "UALLOWED"}, "actions": [action],
    }
    assert (await dispatch(adapter, body)).status == 200
    assert feedback == [("negative", client)]
    for unauthorized in (
        {**body, "user": {"id": "UOTHER"}},
        {**body, "team": {"id": "TUNKNOWN"}},
        {**body, "actions": [{**action, "value": "unexpected"}]},
    ):
        assert (await dispatch(adapter, unauthorized)).status == 200
    assert feedback == [("negative", client)]

    legacy_action = {"type": "button", "action_id": "legacy-action", "value": "original"}
    assert (await dispatch(adapter, {**body, "user": {"id": "UOTHER"}, "actions": [legacy_action]})).status == 200
    assert legacy == [legacy_action]


@pytest.mark.asyncio
async def test_terminal_native_stream_keeps_feedback_on_the_same_message(slack):
    adapter, _, client = slack
    adapter._active_streams["CCHAN"] = {"ts": "1000.2", "sent": "Final"}
    result = await adapter.send(
        "CCHAN", "Final reply", metadata={"feedback_buttons": True, "slack_team_id": "TKNOWN"},
    )
    assert result.success and result.message_id == "1000.2"
    assert client.chat_stopStream.await_args.kwargs["blocks"][0]["type"] == "context_actions"
    assert client.chat_stopStream.await_args.kwargs["markdown_text"] == " reply"
    client.chat_postMessage.assert_not_awaited()
