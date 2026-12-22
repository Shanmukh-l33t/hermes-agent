"""Interrupted-turn reasoning persistence and Nous echo-back (regression for #173583).

When a reasoning model is interrupted mid-stream, the partial assistant row used to be
persisted without reasoning. The next request then failed with HTTP 400 on providers that
require messages[N].reasoning_content (Nous Research Beam). These tests cover the streamed
reasoning accumulator, both interrupt paths, redirect cleanup, and the Nous must-echo pad.
"""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

from agent.agent_runtime_helpers_placeholders import (
    _INTERRUPTED_PLACEHOLDER,
    hidden_interrupt_placeholder_row,
)
from agent.message_sanitization import (
    apply_reasoning_content_policy,
    needs_reasoning_echo,
    reasoning_echo_family,
    reasoning_replay_route,
)
from agent.stream_delivery import StreamDeliveryMixin
from agent.turn_api_call import handle_api_interrupt
from agent.turn_retry_state import TurnRetryState
from run_agent import AIAgent

NOUS_BASE = "https://inference-api.nousresearch.com/v1"


class _DeliveryStub(StreamDeliveryMixin):
    """Minimal host for the delivery mixin: hook enqueue is pre-disabled."""

    def __init__(self):
        self.reasoning_callback = None
        self._stream_reasoning_hooks_enabled = False


def _bare_agent(streamed: str = "", reasoning: str = "") -> AIAgent:
    agent = object.__new__(AIAgent)
    agent._pending_redirect = None
    agent._pending_redirect_lock = threading.Lock()
    agent._interrupt_requested = False
    agent._interrupt_message = None
    agent._current_streamed_assistant_text = streamed
    agent._current_streamed_assistant_reasoning = reasoning
    agent._strip_think_blocks = lambda content: content
    agent.quiet_mode = True
    agent.log_prefix = ""
    agent.thinking_callback = None
    agent._print_fn = lambda *args, **kwargs: None
    agent._persist_session = lambda *args, **kwargs: None
    return agent


def _interrupt(streamed: str = "", reasoning: str = ""):
    messages = [{"role": "user", "content": "start"}]
    verdict = handle_api_interrupt(
        _bare_agent(streamed, reasoning), _retry=TurnRetryState(), thinking_spinner=None,
        messages=messages, conversation_history=[], api_start_time=time.time(),
        interrupted=False, final_response=None,
    )
    return messages, verdict


def _redirect(streamed: str = "", reasoning: str = "", messages=None):
    from agent.conversation_loop import _apply_active_turn_redirect

    agent = _bare_agent(streamed, reasoning)
    agent._stream_needs_break = False
    messages = messages if messages is not None else [{"role": "user", "content": "start"}]
    _apply_active_turn_redirect(agent, messages, "Change course.")
    return agent, messages


def _nous_route():
    return reasoning_replay_route("chat_completions", "nous", "beacon/beam", NOUS_BASE)


# The accumulator


def test_streamed_reasoning_accumulates_and_resets():
    stub = _DeliveryStub()
    stub._fire_reasoning_delta("Let me ")
    stub._fire_reasoning_delta("check the config.", inline=True)

    assert getattr(stub, "_current_streamed_assistant_reasoning", "") == "Let me check the config."

    stub._reset_stream_delivery_tracking()
    assert getattr(stub, "_current_streamed_assistant_reasoning", "") == ""


def test_superseded_writer_reasoning_is_not_accumulated():
    stub = _DeliveryStub()
    stub._current_streamed_assistant_reasoning = "live writer's reasoning"
    stub._stream_writer_tls = SimpleNamespace(token=1)
    stub._stream_writer_token = 2

    stub._fire_reasoning_delta("retry interleaved")

    assert stub._current_streamed_assistant_reasoning == "live writer's reasoning"


# Plain interrupt rows


def test_interrupt_with_partial_keeps_reasoning_on_row():
    messages, _ = _interrupt(streamed="Visible draft.", reasoning="I was inspecting the entry point.")

    row = messages[-1]
    assert (row["role"], row["content"]) == ("assistant", "Visible draft.")
    assert row["reasoning_content"] == "I was inspecting the entry point."
    assert row["reasoning"] == "I was inspecting the entry point."
    assert "I was inspecting the entry point." not in row["content"]
    assert "api_content" not in row


def test_reasoning_only_interrupt_persists_a_hidden_row():
    messages, verdict = _interrupt(reasoning="Half a plan: first...")

    row = messages[-1]
    assert row["role"] == "assistant"
    assert row["display_kind"] == "hidden"
    assert row["api_content"] == _INTERRUPTED_PLACEHOLDER
    assert row["reasoning_content"] == "Half a plan: first..."
    assert row["reasoning"] == "Half a plan: first..."
    assert verdict.final_response.startswith("Operation interrupted: waiting for model response")


def test_runaway_interrupt_does_not_persist_reasoning():
    looped = "I. " * 1941

    messages, _ = _interrupt(streamed=looped, reasoning=looped)

    assert messages[-1]["api_content"] == _INTERRUPTED_PLACEHOLDER
    assert "reasoning_content" not in messages[-1]
    assert "reasoning" not in messages[-1]


def test_empty_interrupt_appends_no_row():
    messages, _ = _interrupt()

    assert [m["role"] for m in messages] == ["user"]


# Redirect rows


def test_redirect_hidden_row_carries_reasoning():
    _, messages = _redirect(reasoning="Interrupted mid-thought.")

    placeholder = messages[-2]
    assert placeholder["display_kind"] == "hidden"
    assert placeholder["api_content"] == _INTERRUPTED_PLACEHOLDER
    assert placeholder["reasoning_content"] == "Interrupted mid-thought."
    assert placeholder["reasoning"] == "Interrupted mid-thought."
    assert placeholder["content"] == ""
    assert "Interrupted mid-thought." not in placeholder["api_content"]
    assert "Interrupted mid-thought." not in messages[-1]["api_content"]


def test_redirect_visible_row_carries_reasoning_and_clears_accumulators():
    agent, messages = _redirect(
        streamed="Visible draft.", reasoning="Reasoning that preceded the draft."
    )

    row = messages[-2]
    assert (row["role"], row["content"]) == ("assistant", "Visible draft.")
    assert row["reasoning_content"] == "Reasoning that preceded the draft."
    assert row["reasoning"] == "Reasoning that preceded the draft."
    assert agent._current_streamed_assistant_reasoning == ""
    assert agent._current_streamed_assistant_text == ""


def test_redirect_runaway_drops_reasoning():
    _, messages = _redirect(streamed="I. " * 1941, reasoning="I. " * 1941)

    placeholder = messages[-2]
    assert placeholder["display_kind"] == "hidden"
    assert "reasoning_content" not in placeholder
    assert "reasoning" not in placeholder


def test_placeholder_row_without_reasoning_keeps_legacy_shape():
    assert hidden_interrupt_placeholder_row() == {
        "role": "assistant", "content": "", "display_kind": "hidden",
        "api_content": _INTERRUPTED_PLACEHOLDER,
    }


# Nous must-echo replay


def test_nous_route_is_must_echo_and_pads_assistant_row():
    assert reasoning_echo_family("nous", "beacon/beam", NOUS_BASE) == "nous"
    assert needs_reasoning_echo("custom", "m", NOUS_BASE) is True
    route = _nous_route()
    assert route.pad is True
    assert "reasoning_content" in route.carriers

    src = {"role": "assistant", "content": "partial reply", "finish_reason": "interrupted"}
    api = dict(src)
    apply_reasoning_content_policy(src, api, route.pad, route.carriers)
    assert api["reasoning_content"] == " "


def test_interrupted_reasoning_replays_on_nous_wire():
    messages, _ = _interrupt(streamed="Visible draft.", reasoning="I was inspecting the entry point.")
    src = messages[-1]
    route = _nous_route()
    api = dict(src)
    apply_reasoning_content_policy(src, api, route.pad, route.carriers)

    assert api["reasoning_content"] == "I was inspecting the entry point."
