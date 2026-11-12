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
