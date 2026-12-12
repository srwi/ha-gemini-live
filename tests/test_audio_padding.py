"""Tests for leading VAD zero-padding stripping and trailing silence padding."""

import asyncio
import struct

from gemini_live.stt import (
    LEADING_PREROLL_BYTES,
    MAX_LEADING_ZERO_BYTES,
    TRAILING_SILENCE_BYTES,
    GeminiLiveSTT,
    _first_active_pcm_offset,
)

from test_stt_barge_in import (
    FakeHass,
    MicStream,
    ScriptedClient,
    ScriptedSession,
    _bind_client,
    _make_entity,
    _metadata,
)


def test_first_active_pcm_offset():
    assert _first_active_pcm_offset(b"") is None
    assert _first_active_pcm_offset(b"\x00\x00" * 100) is None
    # Samples within +-1 count as digital silence
    assert _first_active_pcm_offset(struct.pack("<4h", 0, 1, -1, 0)) is None
    assert _first_active_pcm_offset(struct.pack("<4h", 0, 1, 250, 0)) == 4
    assert _first_active_pcm_offset(struct.pack("<4h", 0, -2, 0, 0)) == 2


async def test_strips_leading_vad_zeros_and_appends_trailing_silence():
    hass = FakeHass()
    entity, manager, _turns = _make_entity(hass, {"api_key": "k"}, GeminiLiveSTT)
    session = ScriptedSession(support_barge_in=False)
    _bind_client(entity, ScriptedClient(session))

    speech = struct.pack("<1600h", *([500, -500] * 800))  # 3200 bytes = 100 ms
    mic = MicStream()
    # 800 ms of leading digital zeros (25600 bytes) followed by 100 ms of speech
    for _ in range(8):
        mic.put(b"\x00\x00" * 1600)
    mic.put(speech)
    mic.close()

    result_future = asyncio.Future()
    session.release_gate.set()
    try:
        await asyncio.wait_for(
            entity._async_run_audio_stream_sdk(
                _metadata(),
                mic.chunks(),
                "k",
                "gemini-4-live",
                "Zephyr",
                "",
                False,
                False,
                False,
                result_future,
                "conversation-pad-1",
                None,
            ),
            5,
        )
        sent = b"".join(session.sent_audio)
        expected = (
            (b"\x00" * LEADING_PREROLL_BYTES)
            + speech
            + (b"\x00" * TRAILING_SILENCE_BYTES)
        )
        assert sent == expected
        assert len(sent) < MAX_LEADING_ZERO_BYTES + len(speech)
        assert session.end_audio_count == 1
    finally:
        await manager.async_close_all()


async def test_empty_stream_sends_nothing():
    hass = FakeHass()
    entity, manager, _turns = _make_entity(hass, {"api_key": "k"}, GeminiLiveSTT)
    session = ScriptedSession(support_barge_in=False)
    _bind_client(entity, ScriptedClient(session))

    mic = MicStream()
    mic.put(b"")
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
                False,
                False,
                False,
                result_future,
                "conversation-empty-1",
                None,
            ),
            5,
        )
        assert session.sent_audio == []
        assert session.end_audio_count == 0
    finally:
        await manager.async_close_all()
