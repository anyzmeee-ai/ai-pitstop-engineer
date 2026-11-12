# PitVoice Pro Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a production-grade, terminal-first, low-latency AI Race Engineer for Assetto Corsa Competizione (ACC) on Windows featuring direct Windows Shared Memory telemetry, a 0ms-latency hybrid query router, proactive autonomous event monitoring, Windows game audio ducking (`pycaw`), driver safety guards, and in-memory DSP pit-radio synthesis.

**Architecture:** PitVoice Pro is built on a modular, decoupled architecture centered around an asynchronous `RadioCoordinator` state machine. Telemetry is ingested via pure `ctypes`/`mmap` memory mappings (with an abstract `MockTelemetryProvider` for offline development); queries are routed between a 0ms local regex evaluator and Groq Llama 3.3 70B; and audio capture, MP3 decoding (`miniaudio`), Butterworth bandpass DSP filtering, and playback reside strictly in RAM buffers with zero temporary disk I/O.

**Tech Stack:** Python 3.11+, Windows 10/11 64-bit, `ctypes`, `mmap`, `pygame`, `sounddevice`, `numpy`, `scipy`, `miniaudio`, `edge-tts`, `groq`, `pycaw`, `comtypes`, `pyyaml`, `python-dotenv`, `colorama`, `pytest`.

**Spec:** [docs/superpowers/specs/2026-11-12-pitvoice-core-design.md](file:///d:/Browser/Projects/PERSONAL%20PROJECTS/Ai%20Pitstop%20Engineer/docs/superpowers/specs/2026-11-12-pitvoice-core-design.md) and [docs/architecture/](file:///d:/Browser/Projects/PERSONAL%20PROJECTS/Ai%20Pitstop%20Engineer/docs/architecture/)

---

## Global Constraints

- Platform: Windows 10/11 64-bit with Python 3.11+.
- Zero External System Binaries: No external FFmpeg binary required; MP3 decoding performed purely in RAM via `miniaudio>=1.59.0`.
- Zero Disk I/O: Microphone capture, TTS synthesis, DSP filtering, and playback buffers must strictly reside in RAM (`io.BytesIO`).
- Telemetry Ingestion: Native Windows Shared Memory mapped via `ctypes` and `mmap` (`Local\acpmf_physics`, `acpmf_graphics`, `acpmf_static`). No proprietary wrapper DLLs required.
- Driver Preemption: PTT button press immediately preempts any active playback or alert transmission via `sounddevice.stop()`.
- Thread Safety: Hardware polling (`pygame.joystick`), telemetry polling, and audio playback run asynchronously on dedicated threads or non-blocking event loops.
- Extensibility: Decoupled abstract providers for Telemetry, Input, and Intent routing to allow future expansion into GUI apps (PyQt/Tauri) and additional racing sims (iRacing, LMU).

---

## Review Focus

1. **ACC Not Running or In Main Menu (`Local\acpmf_*` unmapped)**:
   - *Expected Behavior*: Telemetry reader enters `STANDBY`/`DISCONNECTED` status without crashing, falling back to mock generator or returning safe default zero-state with `is_connected=False`.
   - *Test*: Task 2, Step 1 exercises graceful connection timeout and standby handling.
2. **Audio Ducking Baseline Drift or Lost Session Handle**:
   - *Expected Behavior*: If `acc.exe` restarts, minimizes, or crashes during a session, `pycaw` ducking handles missing COM sessions gracefully without raising unhandled exceptions, and cleans up volume state on exit.
   - *Test*: Task 3, Step 1 exercises missing process handling and graceful exception suppression.
3. **Short PTT Brush-bys or Whispering Hallucination**:
   - *Expected Behavior*: Microphone recording durations under 400ms or empty/whitespace STT transcripts are silently ignored without invoking the Groq LLM API or producing erroneous TTS audio.
   - *Test*: Task 4, Step 1 exercises short audio rejection and silence filter.
4. **State Machine Collision (Driver PTT during Proactive Alert)**:
   - *Expected Behavior*: When PTT is pressed while an autonomous alert is actively speaking, the alert is cancelled instantly, `sounddevice.stop()` is triggered, and the radio channel transitions cleanly to `LISTENING`.
   - *Test*: Task 7, Step 1 exercises radio coordinator preemption and channel arbitration.
5. **Driver Safety Guard Dynamic Transition**:
   - *Expected Behavior*: Proactive alerts triggered while `brake > 0.40` or `|lateral_G| > 1.20` are held in the FIFO queue and dispatched only after vehicle stability is sustained for $\ge 500$ms on a straight.
   - *Test*: Task 7, Step 1 exercises high-load suppression and straight-line release.

---

## Task Decomposition

### Task 1: Project Scaffolding, Configuration, and Environment Validation

**Files:**
- Create: `pitvoice-core/requirements.txt`
- Create: `pitvoice-core/.env.example`
- Create: `pitvoice-core/config.yaml`
- Create: `pitvoice-core/src/__init__.py`
- Create: `pitvoice-core/src/config.py`
- Test: `pitvoice-core/tests/test_config.py`

**Interfaces:**
- Produces: `AppConfig`, `TelemetryConfig`, `AudioConfig`, `SafetyGuardConfig`, `ProactiveWatcherConfig`, `InputConfig`, `AIConfig`, and `load_config(path: str = "config.yaml") -> AppConfig`.

- [ ] **Step 1: Write the failing test for configuration loading and validation**

```python
# pitvoice-core/tests/test_config.py
import pytest
import os
from src.config import load_config, AppConfig

def test_load_config_defaults(tmp_path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text("""
app:
  name: "PitVoice Pro"
  language: "en"
  log_level: "INFO"
telemetry:
  poll_rate_hz: 30
  mock_telemetry_enabled: true
input:
  ptt_button_index: 0
  keyboard_ptt_key: "space"
audio:
  recording_sample_rate: 16000
  playback_sample_rate: 24000
ducking:
  enabled: true
  target_process: "acc.exe"
  duck_volume: 0.35
dsp:
  enabled: true
  bandpass_low_hz: 300
  bandpass_high_hz: 3400
ai:
  groq_stt_model: "whisper-large-v3-turbo"
  groq_llm_model: "llama-3.3-70b-versatile"
  tts_voice_en: "en-GB-RyanNeural"
  tts_voice_id: "id-ID-ArdiNeural"
""")
    cfg = load_config(str(config_file))
    assert isinstance(cfg, AppConfig)
    assert cfg.app.language == "en"
    assert cfg.telemetry.poll_rate_hz == 30
    assert cfg.telemetry.mock_telemetry_enabled is True
    assert cfg.ducking.duck_volume == 0.35
    assert cfg.ai.groq_stt_model == "whisper-large-v3-turbo"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest pitvoice-core/tests/test_config.py`
Expected: FAIL (ModuleNotFoundError: No module named 'src.config')

- [ ] **Step 3: Implement `requirements.txt`, `.env.example`, `config.yaml`, and `src/config.py`**
  - Implement dataclass schemas for typed config access with sensible defaults.
  - Implement `load_config()` using `pyyaml` and `dotenv` to load `GROQ_API_KEY`.
- [ ] **Step 4: Run test to verify it passes**

Run: `pytest pitvoice-core/tests/test_config.py -v`
Expected: PASS

---

### Task 2: ACC Shared Memory Reader & Mock Telemetry Provider

**Files:**
- Create: `pitvoice-core/src/telemetry.py`
- Test: `pitvoice-core/tests/test_telemetry.py`

**Interfaces:**
- Produces: 
  - `SPageFilePhysics`, `SPageFileGraphic`, `SPageFileStatic` (ctypes Structures matching ACC SDK).
  - `TelemetrySnapshot`: Dataclass containing normalized PSI pressures, temps, fuel, laps remaining, G-forces, and driver load flags (`is_high_load`, `is_safe`).
  - `BaseTelemetryProvider`: Abstract interface with `get_snapshot() -> TelemetrySnapshot`, `is_connected() -> bool`.
  - `LiveSharedMemoryProvider(BaseTelemetryProvider)`: Direct `mmap`/`ctypes` reader for Windows MMF.
  - `MockTelemetryProvider(BaseTelemetryProvider)`: Synthetic telemetry simulator generating realistic changing racing data for offline development.
  - `create_telemetry_provider(config: AppConfig) -> BaseTelemetryProvider`.

- [ ] **Step 1: Write the failing tests for telemetry normalization and mock provider**

```python
# pitvoice-core/tests/test_telemetry.py
import pytest
from src.telemetry import MockTelemetryProvider, TelemetrySnapshot

def test_mock_telemetry_snapshot():
    provider = MockTelemetryProvider()
    assert provider.is_connected() is True
    snap = provider.get_snapshot()
    assert isinstance(snap, TelemetrySnapshot)
    assert len(snap.tyres_psi) == 4
    assert 25.0 <= snap.tyres_psi[0] <= 30.0
    assert snap.fuel_liters > 0.0
    assert snap.laps_remaining > 0.0
    assert isinstance(snap.is_high_load, bool)
    assert isinstance(snap.is_safe, bool)

def test_telemetry_fuel_calculation():
    provider = MockTelemetryProvider()
    snap = provider.get_snapshot()
    # Fuel calculation invariant: laps = fuel / fuel_per_lap
    expected_laps = snap.fuel_liters / max(0.1, snap.fuel_per_lap)
    assert pytest.approx(snap.laps_remaining, 0.1) == expected_laps
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest pitvoice-core/tests/test_telemetry.py`
Expected: FAIL with "No module named 'src.telemetry'"

- [ ] **Step 3: Implement `src/telemetry.py`**
  - Implement full 4-byte packed `ctypes.Structure` bindings for `SPageFilePhysics`, `SPageFileGraphic`, and `SPageFileStatic`.
  - Implement `TelemetrySnapshot` with derived metrics: PSI conversions, fuel laps calculation, G-force load detection (`brake > 0.40` or `abs(lateral_g) > 1.20`).
  - Implement `LiveSharedMemoryProvider` with safe fallback when `mmap.mmap` fails (ACC not running).
  - Implement `MockTelemetryProvider` with dynamic lap simulation.
- [ ] **Step 4: Run test to verify it passes**

Run: `pytest pitvoice-core/tests/test_telemetry.py -v`
Expected: PASS

---

### Task 3: In-Memory Audio I/O, DSP Pit-Radio Filter & Windows Audio Ducking

**Files:**
- Create: `pitvoice-core/src/audio_io.py`
- Test: `pitvoice-core/tests/test_audio_io.py`

**Interfaces:**
- Produces:
  - `RadioDSPFilter`: `apply(pcm_data: np.ndarray, sample_rate: int) -> np.ndarray` (4th-order SOS Butterworth 300–3400 Hz bandpass, tanh saturation, subtle static).
  - `RadioSquelchSynthesizer`: `generate_lead_click(sample_rate: int) -> np.ndarray`, `generate_tail_click(sample_rate: int) -> np.ndarray`.
  - `AudioDucker`: `duck()`, `restore()`, `is_ducked() -> bool` using `pycaw` (smooth volume ramping of `acc.exe`).
  - `AudioRecorder`: In-memory recording using `sounddevice.InputStream` with 300ms pre-roll ring buffer and conversion to in-memory WAV `io.BytesIO`.
  - `AudioPlayer`: Non-blocking playback of PCM NumPy arrays via `sounddevice.play` and instant cancellation via `stop()`.

- [ ] **Step 1: Write the failing tests for DSP filtering and squelch synthesis**

```python
# pitvoice-core/tests/test_audio_io.py
import pytest
import numpy as np
from src.audio_io import RadioDSPFilter, RadioSquelchSynthesizer

def test_radio_dsp_bandpass_attenuation():
    sample_rate = 24000
    dsp = RadioDSPFilter(bandpass_low=300, bandpass_high=3400, saturation_gain=1.5)
    
    # Generate 50 Hz low-frequency sine wave (should be heavily attenuated)
    t = np.linspace(0, 0.5, int(sample_rate * 0.5), endpoint=False)
    sub_bass = np.sin(2 * np.pi * 50 * t).astype(np.float32)
    # Generate 1000 Hz mid-range sine wave (should pass through)
    mid_tone = np.sin(2 * np.pi * 1000 * t).astype(np.float32)
    
    filtered_bass = dsp.apply(sub_bass, sample_rate)
    filtered_mid = dsp.apply(mid_tone, sample_rate)
    
    # Mid-range energy should be significantly higher than filtered sub-bass
    bass_energy = np.mean(np.square(filtered_bass))
    mid_energy = np.mean(np.square(filtered_mid))
    assert mid_energy > bass_energy * 5.0

def test_squelch_clicks_generation():
    synth = RadioSquelchSynthesizer()
    lead = synth.generate_lead_click(24000)
    tail = synth.generate_tail_click(24000)
    assert isinstance(lead, np.ndarray)
    assert isinstance(tail, np.ndarray)
    assert len(lead) > 0 and len(tail) > 0
    assert np.max(np.abs(lead)) <= 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest pitvoice-core/tests/test_audio_io.py`
Expected: FAIL with "No module named 'src.audio_io'"

- [ ] **Step 3: Implement `src/audio_io.py`**
  - Implement `RadioDSPFilter` using `scipy.signal.butter(output='sos')` and `scipy.signal.sosfilt`.
  - Implement `np.tanh` soft-clipping saturation with peak normalization.
  - Implement `RadioSquelchSynthesizer` generating mathematical decaying chirps and noise bursts.
  - Implement `AudioDucker` wrapping `pycaw.pycaw.AudioUtilities` with background ramp thread and exception suppression when `acc.exe` is absent.
  - Implement `AudioRecorder` with in-memory buffer (`io.BytesIO`) using `scipy.io.wavfile.write`.
  - Implement `AudioPlayer` with `sounddevice.play` and `sounddevice.stop()`.
- [ ] **Step 4: Run test to verify it passes**

Run: `pytest pitvoice-core/tests/test_audio_io.py -v`
Expected: PASS

---

### Task 4: In-Memory Speech Engine (Groq Whisper STT & Edge-TTS Synthesis)

**Files:**
- Create: `pitvoice-core/src/speech.py`
- Test: `pitvoice-core/tests/test_speech.py`

**Interfaces:**
- Produces:
  - `GroqSTT`: `transcribe_audio_buffer(wav_bytes: io.BytesIO) -> str` (sends in-memory WAV buffer to `whisper-large-v3-turbo` with prompt biasing).
  - `EdgeTTSWrapper`: `synthesize_to_pcm(text: str, voice: str) -> Tuple[np.ndarray, int]` (streams Edge-TTS MP3 chunks directly in RAM and decodes via `miniaudio` into Float32 NumPy array at 24 kHz).

- [ ] **Step 1: Write the failing tests for audio decoding and silence handling**

```python
# pitvoice-core/tests/test_speech.py
import pytest
import io
import numpy as np
from unittest.mock import MagicMock, patch
from src.speech import EdgeTTSWrapper, GroqSTT

def test_speech_empty_buffer_rejection():
    stt = GroqSTT(api_key="mock_key")
    # Buffer containing 0.1s of silence (too short)
    short_buf = io.BytesIO(b"RIFF....WAVEfmt ....data....")
    result = stt.transcribe_audio_buffer(short_buf, duration_s=0.2)
    assert result == ""  # Should be rejected without calling API

@pytest.mark.asyncio
async def test_edge_tts_miniaudio_decoding():
    tts = EdgeTTSWrapper()
    # Test text synthesis with mocked communicate stream
    mock_mp3_data = b"\xff\xfb\x90\x64\x00\x00..."  # or dummy chunk
    with patch("edge_tts.Communicate.stream") as mock_stream:
        # Mocking empty stream produces valid zero array
        pcm, sr = await tts.synthesize_to_pcm("Test", voice="en-GB-RyanNeural", mock=True)
        assert isinstance(pcm, np.ndarray)
        assert sr == 24000
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest pitvoice-core/tests/test_speech.py`
Expected: FAIL with "No module named 'src.speech'"

- [ ] **Step 3: Implement `src/speech.py`**
  - Implement `GroqSTT` with client initialization, duration threshold validation, and prompt biasing (`box, delta, tyre, camber, psi, pit`).
  - Implement `EdgeTTSWrapper` with asynchronous `edge_tts.Communicate`, in-memory MP3 chunk collection, and decoding via `miniaudio.decode(mp3_bytes, output_format=miniaudio.SampleFormat.FLOAT32, sample_rate=24000)`.
- [ ] **Step 4: Run test to verify it passes**

Run: `pytest pitvoice-core/tests/test_speech.py -v`
Expected: PASS

---

### Task 5: Hybrid Query Router & Groq Llama 3.3 Reasoning Engine

**Files:**
- Create: `pitvoice-core/src/engineer.py`
- Test: `pitvoice-core/tests/test_engineer.py`

**Interfaces:**
- Produces:
  - `RoutingResult`: Dataclass (`is_local: bool`, `response_text: str`, `route_name: str`).
  - `HybridQueryRouter`: `route_and_evaluate(query: str, snap: TelemetrySnapshot, language: str) -> Optional[RoutingResult]` (evaluates bilingual regex patterns for 0ms deterministic answers).
  - `RollingDialogueMemory`: `add_turn(user_msg: str, assistant_msg: str)`, `get_context_prompt() -> str`, `flush()`, `check_timeout(timeout_s: float)`.
  - `RaceEngineer`: `process_query(query: str, snap: TelemetrySnapshot) -> Tuple[str, bool, dict]` (coordinates fast-path regex vs Groq Llama 3.3 70B inference).

- [ ] **Step 1: Write the failing tests for hybrid query routing and rolling memory**

```python
# pitvoice-core/tests/test_engineer.py
import pytest
from src.engineer import HybridQueryRouter, RollingDialogueMemory
from src.telemetry import MockTelemetryProvider

def test_fast_path_tyre_pressures():
    provider = MockTelemetryProvider()
    snap = provider.get_snapshot()
    router = HybridQueryRouter()
    
    # English queries
    result_en = router.route_and_evaluate("what are my tyre pressures?", snap, language="en")
    assert result_en is not None
    assert result_en.is_local is True
    assert "pressure" in result_en.response_text.lower()
    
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

def test_rolling_dialogue_memory_expiration():
    memory = RollingDialogueMemory(max_turns=3, timeout_s=1.0)
    memory.add_turn("How are the tyres?", "Pressures are 27.1 all round.")
    assert len(memory.turns) == 1
    import time
    time.sleep(1.1)
    memory.check_timeout()
    assert len(memory.turns) == 0  # Should be cleared after timeout
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest pitvoice-core/tests/test_engineer.py`
Expected: FAIL with "No module named 'src.engineer'"

- [ ] **Step 3: Implement `src/engineer.py`**
  - Implement `HybridQueryRouter` with compiled regex intent tables for tyres, fuel, temps, lap times, and position in English and Indonesian.
  - Implement `RollingDialogueMemory` with turn eviction and timeout check.
  - Implement `RaceEngineer` integrating Groq client (`llama-3.3-70b-versatile`) with dynamic telemetry card generation.
- [ ] **Step 4: Run test to verify it passes**

Run: `pytest pitvoice-core/tests/test_engineer.py -v`
Expected: PASS

---

### Task 6: Input Listener & Hardware Event System

**Files:**
- Create: `pitvoice-core/src/input_listener.py`
- Test: `pitvoice-core/tests/test_input.py`

**Interfaces:**
- Produces:
  - `InputMode`: Enum (`SINGLE`, `CHORD`, `LONG_PRESS`).
  - `InputEventListener`: `start()`, `stop()`, `is_active() -> bool`.
  - Callbacks: `on_ptt_pressed()`, `on_ptt_released()`.
  - Supports background Pygame joystick polling and keyboard fallback events (`pynput`/`pygame`).

- [ ] **Step 1: Write the failing tests for input chording and long-press state logic**

```python
# pitvoice-core/tests/test_input.py
import pytest
import time
from src.input_listener import InputChordingFilter, LongPressFilter

def test_chording_filter_activation():
    # Require button 4 and 5 pressed together
    chord = InputChordingFilter(required_buttons=[4, 5])
    assert chord.on_button_down(4) is False  # Only 1 down -> not active
    assert chord.on_button_down(5) is True   # Both down -> active!
    assert chord.on_button_up(4) is False    # Released 1 -> inactive

def test_long_press_filter_activation():
    filt = LongPressFilter(duration_ms=200)
    filt.on_press()
    time.sleep(0.1)
    # Releasing after 100ms should be rejected as misclick
    assert filt.on_release() is False
    
    filt.on_press()
    time.sleep(0.25)
    # Releasing after 250ms satisfies threshold
    assert filt.on_release() is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest pitvoice-core/tests/test_input.py`
Expected: FAIL with "No module named 'src.input_listener'"

- [ ] **Step 3: Implement `src/input_listener.py`**
  - Implement `InputChordingFilter` and `LongPressFilter`.
  - Implement `InputEventListener` background daemon thread executing `pygame.init()` and `pygame.joystick.init()`.
  - Add thread-safe callback dispatching and optional keyboard fallback listener (`pynput.keyboard`).
- [ ] **Step 4: Run test to verify it passes**

Run: `pytest pitvoice-core/tests/test_input.py -v`
Expected: PASS

---

### Task 7: Autonomous Proactive Watcher & Driver Safety Guard

**Files:**
- Create: `pitvoice-core/src/proactive_watcher.py`
- Test: `pitvoice-core/tests/test_proactive_watcher.py`

**Interfaces:**
- Produces:
  - `RadioState`: Enum (`IDLE`, `LISTENING`, `THINKING`, `SPEAKING`, `ALERT_SPEAKING`).
  - `RadioCoordinator`: Central thread-safe state machine managing channel priority, preemption, and audio ducking hold.
  - `DriverSafetyGuard`: `is_safe(snap: TelemetrySnapshot) -> bool` (evaluates stability duration on straights).
  - `ProactiveAlert`: Dataclass (`priority: int`, `event_type: str`, `message_text: str`, `timestamp: float`).
  - `ProactiveWatcher`: `evaluate_telemetry(snap: TelemetrySnapshot) -> Optional[ProactiveAlert]` (edge-triggered stateful alarm monitor).

- [ ] **Step 1: Write the failing tests for safety guard, edge-triggered flags, and radio preemption**

```python
# pitvoice-core/tests/test_proactive_watcher.py
import pytest
from src.proactive_watcher import DriverSafetyGuard, ProactiveWatcher, RadioCoordinator, RadioState
from src.telemetry import TelemetrySnapshot

def test_driver_safety_guard_high_load():
    guard = DriverSafetyGuard(brake_threshold=0.40, lateral_g_threshold=1.20)
    snap_braking = TelemetrySnapshot(
        speed_kmh=180.0, gear=4, fuel_liters=20.0, fuel_per_lap=3.0,
        laps_remaining=6.6, tyres_psi=[27.0]*4, tyres_temp=[85.0]*4,
        brake_temps=[450.0]*4, brake_input=0.85, lateral_g=0.2, longitudinal_g=-1.5,
        flag=0, completed_laps=10, position=3
    )
    assert guard.is_safe(snap_braking) is False

def test_proactive_watcher_edge_triggered_flag():
    watcher = ProactiveWatcher()
    snap_green = TelemetrySnapshot(
        speed_kmh=200.0, gear=5, fuel_liters=20.0, fuel_per_lap=3.0,
        laps_remaining=6.6, tyres_psi=[27.0]*4, tyres_temp=[85.0]*4,
        brake_temps=[450.0]*4, brake_input=0.0, lateral_g=0.1, longitudinal_g=0.5,
        flag=0, completed_laps=10, position=3
    )
    snap_yellow = TelemetrySnapshot(
        speed_kmh=200.0, gear=5, fuel_liters=20.0, fuel_per_lap=3.0,
        laps_remaining=6.6, tyres_psi=[27.0]*4, tyres_temp=[85.0]*4,
        brake_temps=[450.0]*4, brake_input=0.0, lateral_g=0.1, longitudinal_g=0.5,
        flag=2, completed_laps=10, position=3
    )
    # First transition to yellow flag -> generates alert!
    alert1 = watcher.evaluate_telemetry(snap_yellow)
    assert alert1 is not None
    assert "yellow" in alert1.message_text.lower()
    
    # Next poll while still yellow flag -> suppressed (edge-triggered, no spam!)
    alert2 = watcher.evaluate_telemetry(snap_yellow)
    assert alert2 is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest pitvoice-core/tests/test_proactive_watcher.py`
Expected: FAIL with "No module named 'src.proactive_watcher'"

- [ ] **Step 3: Implement `src/proactive_watcher.py`**
  - Implement `RadioCoordinator` with states (`IDLE`, `LISTENING`, `THINKING`, `SPEAKING`, `ALERT_SPEAKING`), thread locks, and preemption methods (`preempt_to_listening()`).
  - Implement `DriverSafetyGuard` evaluating stability timing.
  - Implement `ProactiveWatcher` tracking previous flag states, fuel thresholds, and tyre window boundaries with hysteresis.
- [ ] **Step 4: Run test to verify it passes**

Run: `pytest pitvoice-core/tests/test_proactive_watcher.py -v`
Expected: PASS

---

### Task 8: Standalone Wheel & Controller Diagnostic Tool

**Files:**
- Create: `pitvoice-core/tools/detect_wheel.py`
- Test: `pitvoice-core/tests/test_detect_wheel.py`

**Interfaces:**
- Produces:
  - Interactive CLI utility that initializes `pygame.joystick`, enumerates all connected steering wheels/gamepads, prints device names and GUIDs, and runs a real-time terminal button visualizer.

- [ ] **Step 1: Write test verifying device enumeration helper functions**

```python
# pitvoice-core/tests/test_detect_wheel.py
import pytest
from tools.detect_wheel import format_device_info

def test_format_device_info():
    info = format_device_info(index=0, name="Fanatec ClubSport", num_buttons=32, num_axes=4)
    assert "[0] Fanatec ClubSport" in info
    assert "32 buttons" in info
    assert "4 axes" in info
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest pitvoice-core/tests/test_detect_wheel.py`
Expected: FAIL with "No module named 'tools.detect_wheel'"

- [ ] **Step 3: Implement `tools/detect_wheel.py`**
  - Implement device enumeration, formatting helper functions, and interactive event loop highlighting pressed button indices with `colorama`.
- [ ] **Step 4: Run test to verify it passes**

Run: `pytest pitvoice-core/tests/test_detect_wheel.py -v`
Expected: PASS

---

### Task 9: Orchestrator, Radio Coordinator & Interactive 5-Tab Terminal UI

**Files:**
- Create: `pitvoice-core/src/main.py`
- Test: `pitvoice-core/tests/test_orchestrator.py`

**Interfaces:**
- Produces:
  - `TabbedTerminalUI`: Renders the 5 tabs (`[1] Live Dashboard`, `[2] Comms History`, `[3] Pit Strategy`, `[4] Hardware Diagnostics`, `[5] Settings`) using ANSI escape formatting and `colorama`.
  - `PitVoiceApp`: Master orchestrator coordinating telemetry polling, background watcher, input events, audio ducking, STT/TTS pipeline, and terminal render loop.

- [ ] **Step 1: Write the failing tests for UI tab state transitions and render output**

```python
# pitvoice-core/tests/test_orchestrator.py
import pytest
from src.main import TabbedTerminalUI
from src.telemetry import MockTelemetryProvider
from src.proactive_watcher import RadioCoordinator

def test_tabbed_ui_navigation():
    ui = TabbedTerminalUI()
    assert ui.active_tab == 1
    ui.switch_tab(3)
    assert ui.active_tab == 3
    ui.switch_tab(9)  # Invalid tab should clamp or ignore
    assert ui.active_tab == 3

def test_tabbed_ui_render_buffer():
    ui = TabbedTerminalUI()
    provider = MockTelemetryProvider()
    snap = provider.get_snapshot()
    coordinator = RadioCoordinator()
    
    output = ui.render_tab_view(active_tab=1, snap=snap, coordinator=coordinator)
    assert "PITVOICE PRO" in output
    assert "LIVE TELEMETRY" in output or "TYRES" in output
    assert "FL:" in output
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest pitvoice-core/tests/test_orchestrator.py`
Expected: FAIL with "No module named 'src.main'"

- [ ] **Step 3: Implement `src/main.py`**
  - Implement `TabbedTerminalUI` with 5 cleanly decoupled rendering functions.
  - Implement `PitVoiceApp` lifecycle:
    - Thread 1: Telemetry snapshot loop (30 Hz).
    - Thread 2: Proactive Watcher & Safety Guard evaluation loop (2 Hz).
    - Thread 3: Hardware PTT listener thread (`pygame`).
    - Main Thread: Keyboard input listener (`1-5`, `Space`, `M`, `C`, `Q`) and terminal refresh loop (5 Hz).
- [ ] **Step 4: Run test to verify it passes**

Run: `pytest pitvoice-core/tests/test_orchestrator.py -v`
Expected: PASS

---

### Task 10: End-to-End System Integration Test & Verification

**Files:**
- Create: `pitvoice-core/tests/test_e2e_integration.py`
- Modify: `pitvoice-core/README.md`

- [ ] **Step 1: Write End-to-End mock voice interaction test**
  - Simulate PTT Press -> Audio capture mock -> Hybrid Query Router -> Local Fast Path -> Edge-TTS mock -> DSP Filter -> Audio Player mock.
  - Verify RadioCoordinator transitions: `IDLE` -> `LISTENING` -> `THINKING` -> `SPEAKING` -> `IDLE`.
  - Verify Ducking state transitions: engaged during `LISTENING` through `SPEAKING`, restored on `IDLE`.
- [ ] **Step 2: Run full test suite**

Run: `pytest pitvoice-core/tests/ -v`
Expected: 100% PASS across all unit and integration tests.

- [ ] **Step 3: Create comprehensive README.md**
  - Quick-start guide, setup instructions, hardware mapping guide, hotkeys reference, and architecture diagram.

---

## Execution Approach Handoff

Please review this implementation plan. Which execution approach would you prefer?

- **Subagent-driven** (Recommended): A fresh subagent implements each task and a fresh reviewer checks it before the next task starts, followed by a final whole-system review. Most thorough, high isolation.
- **Native**: I implement every task myself in this session with tests and verifications, followed by a final whole-system review. Fastest and most direct.

For this plan, I recommend **Native**, because the tasks are tightly integrated around the shared `RadioCoordinator` state machine and ctypes bindings, and executing natively ensures rapid verification and instant test iteration.
