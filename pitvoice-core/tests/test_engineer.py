import pytest
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.engineer import HybridQueryRouter, RollingDialogueMemory, RaceEngineer, RoutingResult
from src.telemetry import MockTelemetryProvider, TelemetrySnapshot
from src.config import AppConfig, AIConfig

def test_fast_path_tyre_pressures():
    provider = MockTelemetryProvider()
    snap = provider.get_snapshot()
    router = HybridQueryRouter()
    
    # English queries
    result_en = router.route_and_evaluate("what are my tyre pressures?", snap, language="en")
    assert result_en is not None
    assert result_en.is_local is True
    assert "pressure" in result_en.response_text.lower()
    assert str(snap.tyres_psi[0]) in result_en.response_text
    
    # Indonesian queries
    result_id = router.route_and_evaluate("bagaimana kondisi tekanan ban?", snap, language="id")
    assert result_id is not None
    assert result_id.is_local is True
    assert "tekanan" in result_id.response_text.lower()

def test_fast_path_fuel_queries():
    provider = MockTelemetryProvider()
    snap = provider.get_snapshot()
    router = HybridQueryRouter()
    
    result = router.route_and_evaluate("how much fuel left?", snap, language="en")
    assert result is not None
    assert result.is_local is True
    assert "liter" in result.response_text.lower() or "lap" in result.response_text.lower()
    
    result_id = router.route_and_evaluate("sisa bensin berapa lagi?", snap, language="id")
    assert result_id is not None
    assert result_id.is_local is True
    assert "liter" in result_id.response_text.lower() or "lap" in result_id.response_text.lower()

def test_fast_path_brake_temps():
    provider = MockTelemetryProvider()
    snap = provider.get_snapshot()
    router = HybridQueryRouter()
    
    result = router.route_and_evaluate("brake temps please", snap, language="en")
    assert result is not None
    assert result.is_local is True
    assert "brake" in result.response_text.lower()

def test_fast_path_lap_times():
    provider = MockTelemetryProvider()
    snap = provider.get_snapshot()
    router = HybridQueryRouter()
    
    result = router.route_and_evaluate("what was my last lap?", snap, language="en")
    assert result is not None
    assert result.is_local is True
    assert snap.last_lap_time in result.response_text

def test_fast_path_position():
    provider = MockTelemetryProvider()
    snap = provider.get_snapshot()
    router = HybridQueryRouter()
    
    result = router.route_and_evaluate("what position am I?", snap, language="en")
    assert result is not None
    assert result.is_local is True
    assert f"P{snap.position}" in result.response_text

def test_deep_path_unmatched_query():
    provider = MockTelemetryProvider()
    snap = provider.get_snapshot()
    router = HybridQueryRouter()
    
    # Strategic question not covered by fast regex -> returns None to signal deep LLM path
    result = router.route_and_evaluate("Should I pit this lap or stay out?", snap, language="en")
    assert result is None

def test_rolling_dialogue_memory_sliding_window():
    memory = RollingDialogueMemory(max_turns=2, timeout_s=10.0)
    memory.add_turn("Query 1", "Answer 1")
    memory.add_turn("Query 2", "Answer 2")
    assert len(memory.turns) == 2
    
    # Adding 3rd turn evicts 1st turn
    memory.add_turn("Query 3", "Answer 3")
    assert len(memory.turns) == 2
    assert memory.turns[0]["driver"] == "Query 2"
    assert memory.turns[1]["driver"] == "Query 3"

def test_rolling_dialogue_memory_timeout_flush():
    memory = RollingDialogueMemory(max_turns=3, timeout_s=0.2)
    memory.add_turn("Query 1", "Answer 1")
    assert len(memory.turns) == 1
    time.sleep(0.3)
    memory.check_timeout()
    assert len(memory.turns) == 0

def test_race_engineer_fast_path_execution():
    cfg = AppConfig()
    engineer = RaceEngineer(cfg)
    provider = MockTelemetryProvider()
    snap = provider.get_snapshot()
    
    response, is_local, stats = engineer.process_query("tyre pressures", snap)
    assert is_local is True
    assert "pressure" in response.lower()
    assert stats["route"] == "local_fast_path"


def test_fast_path_all_intents_zero_llm_calls():
    cfg = AppConfig()
    cfg.ai.groq_api_key = "gsk_fake_should_not_be_called"
    engineer = RaceEngineer(cfg)
    mock_groq = MagicMock()
    mock_groq.chat.completions.create.side_effect = AssertionError("LLM must NOT be called for Fast-Path intents")
    engineer._groq_client = mock_groq

    snap = MockTelemetryProvider().get_snapshot()
    queries_en = [
        "How much fuel left?",
        "Tyre pressures and grip?",
        "Gap to car ahead?",
        "What position am I in?",
        "What was my last lap time?",
        "Weather and track temp?",
        "Any aero damage?",
        "Brake temps check",
        "How much session time left?",
    ]
    for q in queries_en:
        res_text, is_fast, stats = engineer.process_query(q, snap)
        assert is_fast is True, f"Expected fast-path for {q!r}, got stats={stats}"
        assert len(res_text) > 8

    assert not mock_groq.chat.completions.create.called

    # Outlier-only tyre summary highlights hot corner rather than dumping 4-wheel list cleanly
    hot_snap = TelemetrySnapshot(
        tyres_psi=[28.1, 27.0, 27.0, 27.0],
        tyres_temp=[99.0, 84.0, 82.0, 83.0],
        is_live=True,
    )
    hot_res = engineer.router.route_and_evaluate("how are my tyres?", hot_snap, language="en", style="detailed")
    assert hot_res is not None
    assert "front left" in hot_res.response_text.lower()
    assert "99" in hot_res.response_text


def test_spoken_number_normalizer_en_and_id():
    from src.engineer import normalize_for_speech

    assert normalize_for_speech("Gap is 0.4s", "en") == "Gap is four tenths"
    assert normalize_for_speech("Gap ahead is 1.3s", "en") == "Gap ahead is one point three"
    assert normalize_for_speech("Last lap 1:48.320", "en") == "Last lap one forty-eight point three"
    assert normalize_for_speech("You are P4", "en") == "You are P-four"
    assert normalize_for_speech("Fronts at 27.1 PSI", "en") == "Fronts at twenty-seven point one"
    assert normalize_for_speech("Fuel remaining 18.5 L", "en") == "Fuel remaining eighteen point five liters"

    assert normalize_for_speech("Jarak 0.4s", "id") == "Jarak nol koma empat detik"
    assert normalize_for_speech("Lap 1:48.320", "id") == "Lap satu empat delapan koma tiga"
    assert normalize_for_speech("Kamu di P4", "id") == "Kamu di posisi empat"
    assert normalize_for_speech("Tekanan 27.1 PSI", "id") == "Tekanan dua tujuh koma satu"


def test_engineer_styles_and_adaptive_resolution():
    from src.engineer import resolve_effective_style

    base_snap = MockTelemetryProvider().get_snapshot()

    # Fixed modes respect user override
    assert resolve_effective_style("concise", base_snap) == "concise"
    assert resolve_effective_style("natural", base_snap) == "natural"
    assert resolve_effective_style("detailed", base_snap) == "detailed"

    # Adaptive under pressure -> concise
    tight_snap = TelemetrySnapshot(gap_ahead=0.85, gap_behind=2.5, session_type_id=2, total_laps=20, completed_laps=5)
    assert resolve_effective_style("adaptive", tight_snap) == "concise"

    quali_snap = TelemetrySnapshot(gap_ahead=5.0, gap_behind=5.0, session_type_id=1)
    assert resolve_effective_style("adaptive", quali_snap) == "concise"

    final_laps = TelemetrySnapshot(gap_ahead=4.0, gap_behind=4.0, session_type_id=2, total_laps=15, completed_laps=14)
    assert resolve_effective_style("adaptive", final_laps) == "concise"

    spotter_hot_snap = TelemetrySnapshot(gap_ahead=3.5, gap_behind=3.5, session_type_id=2, total_laps=15, completed_laps=5)
    assert resolve_effective_style("adaptive", spotter_hot_snap, spotter_last_active_ts=98.0, now_ts=100.0) == "concise"

    # Adaptive in practice or pitlane -> detailed
    practice_snap = TelemetrySnapshot(session_type_id=0, gap_ahead=5.0, gap_behind=5.0)
    assert resolve_effective_style("adaptive", practice_snap) == "detailed"

    pit_snap = TelemetrySnapshot(is_in_pit=True, session_type_id=2)
    assert resolve_effective_style("adaptive", pit_snap) == "detailed"

    cruising_llm = TelemetrySnapshot(session_type_id=2, total_laps=20, completed_laps=5, gap_ahead=4.5, gap_behind=4.2)
    assert resolve_effective_style("adaptive", cruising_llm, is_llm=True) == "detailed"
    assert resolve_effective_style("adaptive", cruising_llm, is_llm=False) == "natural"

    # Style output comparison on Fast-Path fuel answer
    cfg = AppConfig()
    cfg.ai.engineer_style = "concise"
    concise_reply, _, _ = RaceEngineer(cfg).process_query("fuel remaining", base_snap)
    cfg.ai.engineer_style = "detailed"
    detailed_reply, _, _ = RaceEngineer(cfg).process_query("fuel remaining", base_snap)
    assert len(concise_reply.split()) <= 12
    assert len(detailed_reply.split()) > len(concise_reply.split())


@pytest.mark.asyncio
async def test_streaming_groq_llm_yields_sentences_incrementally():
    cfg = AppConfig()
    cfg.ai.groq_llm_model = "llama-3.1-8b-instant"
    cfg.ai.engineer_style = "natural"
    engineer = RaceEngineer(cfg)

    async def _fake_stream():
        tokens = [
            "Stay out ",
            "one more lap. ",
            "Gap ahead is 1.3s and clearing cleanly.",
        ]
        for tok in tokens:
            delta = MagicMock()
            delta.content = tok
            choice = MagicMock()
            choice.delta = delta
            ev = MagicMock()
            ev.choices = [choice]
            yield ev

    fake_async_client = MagicMock()

    async def _create(**kwargs):
        assert kwargs["model"] == "llama-3.1-8b-instant"
        assert kwargs["stream"] is True
        return _fake_stream()

    fake_async_client.chat.completions.create = _create
    engineer._async_groq_client = fake_async_client

    snap = TelemetrySnapshot(session_type_id=2, total_laps=20, completed_laps=8, gap_ahead=1.3, gap_behind=2.2)
    emitted = []
    async for sent, is_final, meta in engineer.stream_query_sentences(
        "Should I pit this lap or stay out?",
        snap,
    ):
        emitted.append((sent, is_final, meta))

    assert len(emitted) == 2
    assert emitted[0][0] == "Stay out one more lap."
    assert emitted[0][1] is False
    assert emitted[1][1] is True
    assert "one point three" in emitted[1][2]["spoken_text"]
    assert len(engineer.memory.turns) == 1


def test_race_engineer_dynamic_persona_from_voice_profile(monkeypatch):
    monkeypatch.setattr("src.config.is_local_kokoro_available", lambda model_dir=None: True)
    cfg = AppConfig()
    cfg.app.language = "en"
    cfg.ai.tts_engine = "local"
    cfg.ai.tts_voice_local = "am_michael"
    cfg.ai.tts_voice_en = "en-GB-SoniaNeural"
    cfg.ui.engineer_name = "Elena"

    eng = RaceEngineer(cfg)
    captured_prompts = []

    fake_client = MagicMock()

    def _create(**kwargs):
        captured_prompts.append(kwargs["messages"][0]["content"])
        msg = MagicMock()
        msg.content = "Copy Zidane, stay on track."
        choice = MagicMock()
        choice.message = msg
        resp = MagicMock()
        resp.choices = [choice]
        return resp

    fake_client.chat.completions.create = _create
    eng._groq_client = fake_client
    snap = MockTelemetryProvider().get_snapshot()

    eng.process_query("Should we pit for wets right now?", snap, driver_name="Zidane")
    assert captured_prompts[-1].startswith("You are Michael, Zidane's")

    # Switching active voice dynamically updates the LLM persona on the next request
    cfg.ai.tts_voice_local = "af_heart"
    eng.process_query("What about strategy next stint?", snap, driver_name="Zidane")
    assert captured_prompts[-1].startswith("You are Heart, Zidane's")
