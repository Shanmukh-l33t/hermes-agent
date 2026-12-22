"""Regression test for the standalone /model picker callback secret scope.

A standalone gateway resolves ``profile_home`` only when ``config.multiplex_profiles`` is
truthy. When multi-profile hosting is active in-process (``set_multiplex_active(True)``),
``get_secret`` fails closed for the delayed picker callback because that callback runs after
the launch scope of the original ``/model`` message exited.
"""

import types

import hermes_yaml as yaml
import pytest

from agent import secret_scope
from agent.secret_scope import UnscopedSecretError, get_secret
from gateway.config import Platform
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from tui_gateway import launch_profile_policy


class _FakePickerAdapter:
    def __init__(self):
        self.captured_callback = None

    async def send_model_picker(self, *, on_model_selected, **kwargs):
        self.captured_callback = on_model_selected
        return types.SimpleNamespace(success=True)


@pytest.fixture
def standalone_multiplex_home(tmp_path, monkeypatch):
    import gateway.run as gateway_run

    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text(
        yaml.safe_dump({"model": {"default": "claude-sonnet-4-5", "provider": "anthropic"}, "providers": {}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(gateway_run, "_hermes_home", home)
    monkeypatch.setattr("hermes_constants.get_hermes_home", lambda: home)
    monkeypatch.setattr("hermes_cli.config.get_hermes_home", lambda: home)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(secret_scope, "_MULTIPLEX_ACTIVE", False)
    monkeypatch.setattr(launch_profile_policy, "_snapshot", None)
    monkeypatch.setenv("ANTHROPIC_TOKEN", "dummy")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    launch_profile_policy.capture_launch_env()
    secret_scope.set_multiplex_active(True)
    try:
        yield home
    finally:
        secret_scope.set_multiplex_active(False)


@pytest.mark.asyncio
async def test_standalone_model_picker_tap_uses_launch_secret_scope(standalone_multiplex_home, monkeypatch):
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", dict)
    monkeypatch.setattr(
        "hermes_cli.model_switch_providers.list_picker_providers",
        lambda **kw: [{"slug": "anthropic", "name": "Anthropic",
                       "models": ["claude-sonnet-4-5", "claude-opus-4-1"]}],
    )
    adapter = _FakePickerAdapter()
    runner = object.__new__(GatewayRunner)
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner._voice_mode = {}
    runner._session_model_overrides = {}
    runner._running_agents = {}
    event = MessageEvent(
        text="/model",
        message_type=MessageType.TEXT,
        source=SessionSource(platform=Platform.TELEGRAM, chat_id="12345", chat_type="dm"),
    )

    assert await runner._handle_model_command(event) is None
    assert adapter.captured_callback is not None

    reply = await adapter.captured_callback("12345", "claude-opus-4-1", "anthropic")

    assert "is not connected" not in reply
    assert runner._session_model_overrides, reply
    with pytest.raises(UnscopedSecretError):
        get_secret("ANTHROPIC_TOKEN")
