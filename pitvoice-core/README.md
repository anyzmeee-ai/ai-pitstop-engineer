# 🏎️ PitVoice Pro — Autonomous & Hybrid AI Race Engineer for ACC

**PitVoice Pro** is a production-grade, low-latency, terminal-first AI Race Engineer for **Assetto Corsa Competizione (ACC)** on Windows 10/11. 

Designed for competitive sim racers, it connects directly to ACC's native Windows Shared Memory, provides instant 0ms responses for routine telemetry questions via local regex, routes complex strategic queries to Groq Llama 3.3 70B, attenuates game audio automatically (`pycaw`), guards the driver from distraction during heavy braking or mid-apex cornering, and synthesizes authentic pit-wall radio audio with bandpass DSP and mic squelch beeps.

---

## 🌟 Key Features

1. **Native Windows Shared Memory Reader (`ctypes` + `mmap`)**:
   - Reads `Local\acpmf_physics`, `acpmf_graphics`, and `acpmf_static` directly with zero external binary wrappers.
   - Computes normalized tyre pressures (PSI), core temps, brake disc temps, fuel consumption per lap, and G-force driver loads.
   - Includes a built-in `MockTelemetryProvider` for full offline development and testing without opening the game.
2. **Hybrid Query Router (Zero-Latency Local vs Deep AI)**:
   - **Fast Path (0ms LLM Latency, 0 tokens)**: Local regex matches queries about tyres, fuel, temps, lap times, and positions, answering instantly in plain speech.
   - **Cognitive Strategic Path (Groq Llama 3.3 70B)**: Complex strategic and tactical queries are dispatched to Groq with dynamic telemetry cards and rolling multi-turn context.
3. **Windows Audio Ducking (`pycaw`) with Anti-Pumping**:
   - Automatically attenuates `acc.exe` master volume to 35% during radio comms.
   - Holds ducking continuously across the entire thinking and speaking turn, preventing annoying audio pumping.
4. **Driver Safety Guard (Anti-Distraction)**:
   - Proactive warnings are strictly suppressed when `brake > 40%` or `|lateral_G| > 1.2G`, waiting until the car is stable on a straightaway for 500ms before transmitting.
   - Driver-initiated PTT queries bypass the safety guard and answer immediately.
5. **Autonomous Proactive Event Watcher**:
   - Edge-triggered notifications for yellow flags, critical fuel alerts (<1.5 laps), low fuel warnings (<3.0 laps), and pit window status.
6. **Realistic Pit-Radio DSP Signal Processing**:
   - 4th-order SOS Butterworth bandpass filter (300 Hz – 3400 Hz).
   - Tanh soft-clipping saturation and subtle RF noise.
   - Synthetic mathematical lead chirps and tail squelch clicks.
   - Pure in-memory streaming with `miniaudio` (zero external FFmpeg requirement).
7. **Interactive 5-Tab Terminal Console (Option B)**:
   - `[1] Live Dashboard`: Real-time race monitor, color-coded tyre matrix, G-force load, and radio channel state.
   - `[2] Comms History`: Full radio transcript with millisecond latency metrics.
   - `[3] Pit Strategy`: Stint length calculator, fuel to add, and pit window countdown.
   - `[4] Hardware Diagnostics`: Wheel button debugger, mic meter, and audio test squelch.
   - `[5] Settings`: Runtime language toggle (EN/ID) and live hot-reload.

---

## 📂 Project Structure

```text
pitvoice-core/
├── .env.example              # Template for API keys
├── .env                      # Secrets (GROQ_API_KEY)
├── config.yaml               # Master application configuration
├── requirements.txt          # Python dependencies
├── README.md                 # Complete documentation
├── tools/
│   └── detect_wheel.py       # Standalone wheel button index detector
├── src/
│   ├── __init__.py
│   ├── config.py             # Typed configuration loader & validator
│   ├── telemetry.py          # ACC Shared Memory reader & mock simulator
│   ├── audio_io.py           # In-memory mic recorder, pycaw ducking, & DSP filter
│   ├── speech.py             # Groq Whisper STT & in-memory Edge-TTS miniaudio synthesis
│   ├── engineer.py           # Hybrid query router & Groq Llama 3.3 reasoning engine
│   ├── input_listener.py     # Background Pygame wheel listener & chording
│   ├── proactive_watcher.py  # Autonomous event watcher & Driver Safety Guard
│   └── main.py               # Master orchestrator & 5-tab interactive terminal UI
└── tests/
    ├── test_config.py
    ├── test_telemetry.py
    ├── test_audio_io.py
    ├── test_speech.py
    ├── test_engineer.py
    ├── test_input.py
    ├── test_proactive_watcher.py
    ├── test_detect_wheel.py
    ├── test_orchestrator.py
    └── test_e2e_integration.py
```

---

## 🚀 Quick Start Guide

### 1. Prerequisites
- Windows 10/11 (64-bit)
- Python 3.11+
- Free Groq Cloud API Key (from [console.groq.com](https://console.groq.com))

### 2. Installation
```powershell
# Navigate to the project directory
cd pitvoice-core

# Install dependencies
pip install -r requirements.txt
```

### 3. Configure API Key
Create a `.env` file in `pitvoice-core/`:
```ini
GROQ_API_KEY=gsk_your_groq_api_key_here
```

### 4. Detect Your Wheel Button
Run the interactive hardware diagnostic tool to identify the button index on your steering wheel rim or gamepad:
```powershell
python tools/detect_wheel.py
```
Press your desired PTT button. The tool will print:
`[BUTTON PRESSED] Index: 5 -> Set ptt_button_index: 5 in config.yaml`

Set that index in `config.yaml`:
```yaml
input:
  ptt_button_index: 5
  keyboard_fallback_enabled: true
  keyboard_ptt_key: "space"
```

### 5. Launch PitVoice Pro
```powershell
python src/main.py
```

---

## 🎮 Controls & Hotkeys

| Key | Action |
| :--- | :--- |
| **`[1]` - `[5]`** | Switch active menu tab in the terminal console |
| **`[Space]`** | Push-To-Talk (Hold to speak, release to send) — keyboard fallback |
| **`[M]`** | Toggle Mock Telemetry mode on/off (test without launching ACC) |
| **`[C]`** | Clear radio transcript history log |
| **`[L]`** | Toggle language between English (`en`) and Indonesian (`id`) |
| **`[Q]`** / `Ctrl+C` | Safe exit and restore `acc.exe` audio volume |

---

## 🧪 Running Unit & Integration Tests

```powershell
pytest tests/ -v
```
All 42 test cases across all modules execute in under 3 seconds.

---

## 🛣️ Extensibility & Desktop App Roadmap
PitVoice Pro is architected with decoupled, abstract providers (`BaseTelemetryProvider`, `InputEventListener`, `HybridQueryRouter`).
- **Standalone `.exe`**: Easily compiled using `pyinstaller --onefile src/main.py`.
- **Desktop GUI (Future)**: The backend modules can be linked directly to modern UI frameworks (PyQt6, PySide6, or a Tauri web interface) without rewriting core racing logic.
