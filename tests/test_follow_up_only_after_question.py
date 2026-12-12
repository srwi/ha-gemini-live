"""Tests for the optional 'listen for a follow-up only after a question' mode."""

import asyncio
from types import SimpleNamespace

import pytest
from gemini_live.const import CONF_FOLLOW_UP_ONLY_AFTER_QUESTION
from gemini_live.conversation import GeminiLiveConversationAgent
from gemini_live.live import LiveEvent, LiveToolCall
from gemini_live.runtime import LiveSessionManager
from gemini_live.stt import (
    END_CONVERSATION_TOOL_NAME,
    KEEP_LISTENING_TOOL_NAME,
    GeminiLiveSTT,
    _add_end_conversation_instruction,
    _add_end_conversation_tool,
    _is_clean_action_done_result,
    _streaming_tts_placeholder,
    follow_up_only_after_question,
)
from test_stt_barge_in import (
    AUDIO_A,
    MIC_CHUNK,
    FakeHass,
    MicStream,
    ScriptedClient,
    ScriptedSession,
    _bind_client,
    _make_entity,
    _metadata,
)

CONVERSATION_ID = "conv-1"


def test_default_keeps_listening_after_every_reply():
    manager = LiveSessionManager()

    assert manager.should_continue_conversation(CONVERSATION_ID)
    assert manager.should_continue_conversation(
        CONVERSATION_ID, only_after_question=False
    )


def test_only_after_question_stops_listening_unless_requested():
    manager = LiveSessionManager()

    assert not manager.should_continue_conversation(
        CONVERSATION_ID, only_after_question=True
    )

    manager.request_listen(CONVERSATION_ID)
    assert manager.should_continue_conversation(
        CONVERSATION_ID, only_after_question=True
    )


def test_listen_request_is_cleared_for_the_next_turn():
    manager = LiveSessionManager()
    manager.request_listen(CONVERSATION_ID)

    manager.reset_conversation(CONVERSATION_ID)

    assert not manager.should_continue_conversation(
        CONVERSATION_ID, only_after_question=True
    )


def test_end_conversation_wins_over_a_listen_request():
    manager = LiveSessionManager()
    manager.request_listen(CONVERSATION_ID)

    manager.complete_conversation(CONVERSATION_ID)

    assert not manager.should_continue_conversation(
        CONVERSATION_ID, only_after_question=True
    )
    assert not manager.should_continue_conversation(CONVERSATION_ID)


def test_keep_listening_tool_and_instruction_only_when_enabled():
    default_tools = [tool.name for tool in _add_end_conversation_tool([])]
    enabled_tools = [
        tool.name for tool in _add_end_conversation_tool([], keep_listening=True)
    ]

    assert default_tools == [END_CONVERSATION_TOOL_NAME]
    assert enabled_tools == [END_CONVERSATION_TOOL_NAME, KEEP_LISTENING_TOOL_NAME]
    assert KEEP_LISTENING_TOOL_NAME not in _add_end_conversation_instruction("x")
    assert KEEP_LISTENING_TOOL_NAME in _add_end_conversation_instruction(
        "x", keep_listening=True
    )


def test_option_defaults_to_off():
    assert not follow_up_only_after_question({})
    assert follow_up_only_after_question({CONF_FOLLOW_UP_ONLY_AFTER_QUESTION: True})


def test_control_tools_are_marked_non_blocking():
    tools = _add_end_conversation_tool([], keep_listening=True)

    assert all(tool.non_blocking for tool in tools)


def test_streaming_placeholder_exceeds_ha_stream_threshold():
    placeholder_a = _streaming_tts_placeholder("-- gemini live --", "turn-a")
    placeholder_b = _streaming_tts_placeholder("-- gemini live --", "turn-b")

    assert len(placeholder_a) > 60
    assert placeholder_a != placeholder_b
    assert "turn-a" in placeholder_a


def test_clean_action_done_detection():
    assert _is_clean_action_done_result(
        {"response_type": "action_done", "data": {"success": [{"name": "Büro"}], "failed": []}}
    )
    assert not _is_clean_action_done_result(
        {"response_type": "action_done", "data": {"success": [], "failed": [{"name": "Ofen"}]}}
    )
    assert not _is_clean_action_done_result(
        {"response_type": "action_done", "error": "failed"}
    )
    assert not _is_clean_action_done_result({"response_type": "query_answer"})


@pytest.mark.parametrize(
    "tool_result,reply_text,expected_continue",
    [
        (
            {"response_type": "action_done", "data": {"success": [{"name": "Büro"}], "failed": []}},
            "Okay.",
            False,
        ),
        (
            {"response_type": "action_done", "data": {"success": [], "failed": [{"name": "Ofen"}]}},
            "Meinst du das Wohnzimmerlicht?",
            True,
        ),
        (
            {"error": "Entity not found"},
            "Welches Licht meinst du?",
            True,
        ),
        (
            {"response_type": "query_answer", "data": {"success": []}},
            "Soll ich es einschalten?",
            True,
        ),
    ],
)
@pytest.mark.parametrize("transcribe", [False, True])
async def test_spurious_keep_listening_suppressed_after_clean_action_voice(
    monkeypatch, tool_result, reply_text, expected_continue, transcribe
):
    hass = FakeHass()
    entity, manager, _turns = _make_entity(
        hass,
        {
            "api_key": "k",
            CONF_FOLLOW_UP_ONLY_AFTER_QUESTION: True,
        },
        GeminiLiveSTT,
    )

    async def fake_get_api(**_kwargs):
        async def call_tool(_tool_input):
            return tool_result

        return SimpleNamespace(
            tools=[],
            api_prompt="",
            custom_serializer=None,
            async_call_tool=call_tool,
        )

    monkeypatch.setattr("gemini_live.stt.llm.async_get_api", fake_get_api)

    class ActionSession(ScriptedSession):
        def __init__(self):
            super().__init__(support_barge_in=False)
            self.tool_responses = []

        async def send_tool_responses(self, responses):
            self.tool_responses.extend(responses)

        async def receive(self):
            yield LiveEvent(input_transcript="Büro an")
            yield LiveEvent(
                tool_calls=[
                    LiveToolCall("HassTurnOn", "act-1", {"area": "Büro"}),
                    LiveToolCall(KEEP_LISTENING_TOOL_NAME, "kl-1", {}),
                ]
            )
            yield LiveEvent(audio=AUDIO_A, output_transcript=reply_text)
            yield LiveEvent(turn_complete=True)

    session = ActionSession()
    _bind_client(entity, ScriptedClient(session))
    mic = MicStream()
    mic.put(MIC_CHUNK)
    mic.close()
    result_future = asyncio.Future()
    try:
        await asyncio.wait_for(
            entity._async_run_audio_stream_sdk(
                _metadata(),
                mic.chunks(),
                "k",
                "gemini-4-live",
                "Zephyr",
                "",
                transcribe,
                False,
                False,
                result_future,
                CONVERSATION_ID,
                None,
            ),
            5,
        )
        assert (
            manager.should_continue_conversation(
                CONVERSATION_ID, only_after_question=True
            )
            is expected_continue
        )
    finally:
        await manager.async_close_all()


async def test_spurious_keep_listening_suppressed_after_clean_action_typed():
    hass = FakeHass()
    entity, manager, _turns = _make_entity(
        hass,
        {
            "api_key": "k",
            "model": "gemini-4-live",
            "voice": "Zephyr",
            CONF_FOLLOW_UP_ONLY_AFTER_QUESTION: True,
        },
        GeminiLiveSTT,
    )
    agent = GeminiLiveConversationAgent(hass, entity.entry)

    async def fake_llm_api(_context):
        async def call_tool(_tool_input):
            return {
                "response_type": "action_done",
                "data": {"success": [{"name": "Büro"}], "failed": []},
            }

        return SimpleNamespace(async_call_tool=call_tool), [], "Test"

    agent._async_get_llm_api = fake_llm_api

    class TypedActionSession(ScriptedSession):
        def __init__(self):
            super().__init__(support_barge_in=False)

        async def send_text(self, _text):
            return None

        async def send_tool_responses(self, _responses):
            return None

        async def receive(self):
            yield LiveEvent(
                tool_calls=[
                    LiveToolCall("HassTurnOn", "act-1", {"area": "Büro"}),
                    LiveToolCall(KEEP_LISTENING_TOOL_NAME, "kl-1", {}),
                ]
            )
            yield LiveEvent(audio=AUDIO_A, output_transcript="Okay.")
            yield LiveEvent(turn_complete=True)

    _bind_client(agent, ScriptedClient(TypedActionSession()))
    user_input = SimpleNamespace(as_llm_context=lambda _domain: None)
    try:
        response = await agent._async_process_text_live(
            "Büro an", user_input, CONVERSATION_ID
        )
        assert response == "Okay."
        assert not manager.should_continue_conversation(
            CONVERSATION_ID, only_after_question=True
        )
    finally:
        await manager.async_close_all()
