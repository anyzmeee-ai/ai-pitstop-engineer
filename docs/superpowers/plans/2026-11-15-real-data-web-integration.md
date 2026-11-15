# Real Data & ACC Web Integration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Connect the PitVoice visual dashboard (`preview.html`) to real Assetto Corsa Competizione (ACC) telemetry, live microphone audio Push-to-Talk, AI Race Engineer reasoning, and neural voice synthesis via a local FastAPI/WebSocket server, with single-click launcher and packaging capability.

**Architecture:** A lightweight local FastAPI + WebSocket bridge in `pitvoice-core/src/server.py` reads real-time ACC Shared Memory (falling back seamlessly to physics-based mock when ACC is not running), streams 30Hz telemetry packets to `preview.html`, coordinates microphone recording and wheel/keyboard PTT events, executes AI reasoning (Groq/Gemini/Ollama) with real telemetry context, and generates Edge-TTS radio audio with VHF DSP squelch. `run.py` serves as the master launcher and can be compiled into a standalone `.exe`.

**Tech Stack:** Python 3.13, FastAPI, Uvicorn, WebSockets, ctypes/mmap (ACC Shared Memory), sounddevice, edge-tts, Groq/Gemini API, Tailwind CSS/HTML5/WebSockets/Web Audio API, PyInstaller.

**Spec:** `docs/superpowers/plans/2026-11-15-real-data-web-integration.md` and `DESIGN_SYSTEM.md`.

## Global Constraints

- Never break existing 48 unit tests in `pitvoice-core/tests/`.
- Maintain dark carbon styling (`#0B0D10`, `#13161C`, `#1C2029`, `#242933`, `#FF8000`) across all UI views.
- Ensure graceful degradation: if ACC is not open, the system must automatically switch to simulation standby so the user can test the UI and voice features without launching the game.
- Keep latency minimal: Telemetry stream at 25-30 Hz; AI voice fast-path response < 500ms.
- Store sensitive credentials (API keys) securely in local `.env` / `config.yaml` or browser `localStorage`, never exposed externally.

## Review Focus

1. **ACC Shared Memory disconnect/reconnect**: When ACC starts, closes, or restarts during a session, the server must automatically detect state changes without crashing.
2. **WebSocket connection drops**: Frontend must auto-reconnect to `ws://localhost:8000` with exponential backoff if the server restarts.
3. **PTT input race conditions**: Physical wheel button, keyboard spacebar, and UI PTT button must share one unified mutex state (`RadioCoordinator`).
4. **Audio device unavailability**: If a configured microphone or speaker is unplugged, system must fall back to default OS devices gracefully.
5. **No Internet / Offline mode**: If internet is down or Groq/Gemini fails, the deterministic rules engine must provide instant voice callouts.

---

### Task 1: Telemetry & Web Bridge Server (`pitvoice-core/src/server.py`)

**Files:**
- Create: `pitvoice-core/src/server.py`
- Test: `pitvoice-core/tests/test_server.py`

**Description:**
Create the FastAPI application that serves the web dashboard, static assets, and provides a 30Hz WebSocket endpoint (`/ws/telemetry`) streaming live ACC telemetry snapshots.

**Step-by-step Implementation:**
- [ ] **Step 1: Write test for FastAPI server and telemetry WebSocket in `pitvoice-core/tests/test_server.py`**
  - Test `/api/status` returns correct ACC connection status and provider mode.
  - Test WebSocket `/ws/telemetry` connects and sends a valid telemetry JSON snapshot matching `TelemetrySnapshot` fields.
  - Test static file route serves `preview.html`.
- [ ] **Step 2: Run test to verify it fails**
  - Run: `python -m pytest pitvoice-core/tests/test_server.py -q`
- [ ] **Step 3: Implement `pitvoice-core/src/server.py`**
  - Initialize FastAPI app with CORS middleware.
  - Mount static assets: `/assets`, `/audio_samples`.
  - Add root route `/` returning `preview.html`.
  - Add background async telemetry loop polling `BaseTelemetryProvider` at 25-30 Hz.
  - Add `/ws/telemetry` WebSocket endpoint broadcasting snapshot JSON + circuit trace points (speed, throttle, brake).
  - Add `/api/status` endpoint.
- [ ] **Step 4: Run test to verify it passes**
  - Run: `python -m pytest pitvoice-core/tests/test_server.py -q`
- [ ] **Step 5: Git commit**
  - Commit message: `feat(server): add fastapi telemetry streaming websocket and static file server`

---

### Task 2: Radio & AI Voice Communication Endpoints

**Files:**
- Modify: `pitvoice-core/src/server.py`
- Test: `pitvoice-core/tests/test_server_radio.py`

**Description:**
Add voice and radio coordination to `server.py`: WebSocket `/ws/radio` for PTT sync and proactive alerts, plus `/api/radio/query` for processing driver questions through `RaceEngineer` and returning audio synthesized with `EdgeTTSWrapper` and DSP squelch.

**Step-by-step Implementation:**
- [ ] **Step 1: Write test for radio endpoints in `pitvoice-core/tests/test_server_radio.py`**
  - Test `/api/radio/query` processes question with mocked telemetry and returns text response + audio.
  - Test `/ws/radio` receives PTT trigger and broadcasts state changes (`SPEAKING`, `IDLE`).
  - Test proactive alert broadcast (e.g., low fuel or high tyre pressure).
- [ ] **Step 2: Run test to verify it fails**
  - Run: `python -m pytest pitvoice-core/tests/test_server_radio.py -q`
- [ ] **Step 3: Implement radio endpoints in `pitvoice-core/src/server.py`**
  - Integrate `RadioCoordinator`, `RaceEngineer`, `AudioRecorder`, `EdgeTTSWrapper`, and `RadioDSPFilter`.
  - Add `/api/radio/query` POST endpoint.
  - Add `/ws/radio` WebSocket endpoint for real-time PTT state and alerts.
  - Connect hardware `InputEventListener` callback to broadcast PTT events to connected web clients.
- [ ] **Step 4: Run test to verify it passes**
  - Run: `python -m pytest pitvoice-core/tests/test_server_radio.py -q`
- [ ] **Step 5: Git commit**
  - Commit message: `feat(server): integrate radio coordinator, ai speech processing, and ptt websocket`

---

### Task 3: Configuration & Settings Sync API

**Files:**
- Modify: `pitvoice-core/src/server.py`
- Modify: `pitvoice-core/src/config.py`
- Test: `pitvoice-core/tests/test_server_settings.py`

**Description:**
Add `/api/settings` GET and POST endpoints so the web dashboard can load and save driver configuration (`config.yaml` / `.env`), including voice selection, engineer's name, user callsign, AI backend (Groq/Gemini/Local), API key, and microphone device.

**Step-by-step Implementation:**
- [ ] **Step 1: Write test for settings sync in `pitvoice-core/tests/test_server_settings.py`**
  - Test GET `/api/settings` returns current AppConfig as JSON.
  - Test POST `/api/settings` updates AppConfig and persists changes.
- [ ] **Step 2: Run test to verify it fails**
  - Run: `python -m pytest pitvoice-core/tests/test_server_settings.py -q`
- [ ] **Step 3: Implement settings endpoints in `pitvoice-core/src/server.py`**
  - Add GET `/api/settings` returning serialized configuration.
  - Add POST `/api/settings` validating and saving updated configuration to `config.yaml`.
- [ ] **Step 4: Run test to verify it passes**
  - Run: `python -m pytest pitvoice-core/tests/test_server_settings.py -q`
- [ ] **Step 5: Git commit**
  - Commit message: `feat(server): add settings persistence and synchronization api`

---

### Task 4: Frontend Live Telemetry & Radio WebSocket Client (`preview.html`)

**Files:**
- Modify: `preview.html`
- Test: Node.js syntax & DOM integration script validator

**Description:**
Update `preview.html` to connect to `ws://localhost:8000/ws/telemetry` and `ws://localhost:8000/ws/radio`. Replace hardcoded mock values with real-time ACC telemetry for Speed, RPM, Gear, Fuel, Tyres, Brakes, Delta, Circuit Trace, and integrate real PTT audio sending.

**Step-by-step Implementation:**
- [ ] **Step 1: Add WebSocket Client connection logic in `preview.html`**
  - Connect to `ws://${location.host}/ws/telemetry` and `ws://${location.host}/ws/radio`.
  - Handle auto-reconnect on disconnect.
  - Update top status badge: `● ACC CONNECTED (LIVE)` vs `○ STANDBY (SIMULATION)`.
- [ ] **Step 2: Bind Telemetry Snapshot to DOM**
  - Update Dashboard: `metric-speed`, `metric-gear`, `metric-rpm`, `rpm-bar`, `metric-fuel`, `metric-laps`.
  - Update Tyres & Brakes: 4 tyre PSI values and color states (window 26.8-27.3 PSI), 4 tyre temps, 4 brake disc temps.
  - Update Strategy: fuel per lap, laps completed, pit window status.
  - Update Circuit Telemetry view: update speed, throttle, and brake traces dynamically as the car progresses around the track.
- [ ] **Step 3: Bind Radio & PTT System**
  - Connect Master START/STOP button to server session state.
  - Synchronize PTT button state (Spacebar, wheel button, UI button) with backend `/ws/radio`.
  - Send driver speech/query to backend `/api/radio/query` and play returned engineer audio.
  - Append real transcript to `comms-log` and `comms-log-full`.
- [ ] **Step 4: Bind Settings View to `/api/settings`**
  - Load settings from backend on page load.
  - Save settings to backend when clicking "Simpan" buttons.
- [ ] **Step 5: Verify JavaScript syntax and run unit tests**
  - Run: Node.js validator script on all `<script>` tags in `preview.html`.
  - Run: `python -m pytest pitvoice-core/tests -q`.
- [ ] **Step 6: Git commit**
  - Commit message: `feat(ui): bind preview.html to live acc telemetry and radio websockets`

---

### Task 5: Master Application Launcher & Standalone Executable Packaging

**Files:**
- Modify: `run.py`
- Create: `build_exe.py`
- Test: `pitvoice-core/tests/test_launcher.py`

**Description:**
Update `run.py` to serve as the unified application launcher that starts the FastAPI server, initializes the telemetry provider, and automatically opens the user's default browser to `http://localhost:8000`. Provide `build_exe.py` with PyInstaller configuration to produce a standalone `.exe`.

**Step-by-step Implementation:**
- [ ] **Step 1: Update `run.py` with CLI arguments and auto-browser launch**
  - Add arguments: `--port 8000`, `--no-browser`, `--cli` (for terminal mode).
  - Default mode: launches web server and calls `webbrowser.open("http://localhost:8000")`.
- [ ] **Step 2: Write test for launcher options in `pitvoice-core/tests/test_launcher.py`**
  - Verify argument parsing and server initialization config.
- [ ] **Step 3: Create `build_exe.py` with PyInstaller spec**
  - Packages Python runtime, FastAPI, ctypes ACC SDK, `preview.html`, `assets/`, `audio_samples/`.
  - Generates `PitVoice.exe` with custom headset icon.
- [ ] **Step 4: Run test to verify it passes**
  - Run: `python -m pytest pitvoice-core/tests/test_launcher.py -q`
- [ ] **Step 5: Git commit**
  - Commit message: `feat(launcher): add automated browser launch and pyinstaller build script`

---

### Task 6: Full Verification & End-to-End Test

**Files:**
- Run complete test suite: `python -m pytest pitvoice-core/tests -v`
- Run live server test: verify `http://localhost:8000` responds with 200, WebSocket delivers snapshots, and radio query generates voice audio.

**Step-by-step Implementation:**
- [ ] **Step 1: Run all backend tests**
  - Run: `python -m pytest pitvoice-core/tests -q`
- [ ] **Step 2: Run server dry-run test**
  - Run temporary Python script to test FastAPI boot, telemetry broadcast, and graceful shutdown.
- [ ] **Step 3: Sync artifact preview**
  - Copy `preview.html` to conversation artifact directory.
- [ ] **Step 4: Final Git commit**
  - Commit message: `chore: verify end-to-end real data integration and clean working tree`
