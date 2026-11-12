# Master Design Specification: PitVoice Pro — Autonomous & Hybrid AI Race Engineer

**Date:** 2026-11-12  
**Status:** SPECIFICATION COMPLETE - Ready for User Approval  
**Target Platform:** Windows 10/11 (Python 3.11+)  
**Product:** `pitvoice-core` ("PitVoice Pro")  

---

## 1. Intent & Overview
**PitVoice Pro** is an autonomous, hybrid, low-latency AI Race Engineer engineered for Assetto Corsa Competizione (ACC) on Windows. Built for competitive sim racers, it combines direct Windows Shared Memory telemetry, a 0ms-latency hybrid query router, proactive autonomous event monitoring, Windows game audio ducking (`pycaw`), driver safety guards, and in-memory DSP pit-radio synthesis.

The project specifications have been organized into focused, modular technical documents:
- [01. System Overview & Architecture](file:///d:/Browser/Projects/PERSONAL%20PROJECTS/Ai%20Pitstop%20Engineer/docs/architecture/01-system-overview.md)
- [02. Telemetry & Shared Memory Specification](file:///d:/Browser/Projects/PERSONAL%20PROJECTS/Ai%20Pitstop%20Engineer/docs/architecture/02-telemetry-shared-memory.md)
- [03. Hybrid Query Router & Intelligence Pipeline](file:///d:/Browser/Projects/PERSONAL%20PROJECTS/Ai%20Pitstop%20Engineer/docs/architecture/03-hybrid-query-router.md)
- [04. Proactive Watcher & Driver Safety Guard](file:///d:/Browser/Projects/PERSONAL%20PROJECTS/Ai%20Pitstop%20Engineer/docs/architecture/04-proactive-watcher-safety-guard.md)
- [05. Audio Ducking & Radio DSP Engine](file:///d:/Browser/Projects/PERSONAL%20PROJECTS/Ai%20Pitstop%20Engineer/docs/architecture/05-audio-ducking-dsp.md)
- [06. Input & Controller Subsystem](file:///d:/Browser/Projects/PERSONAL%20PROJECTS/Ai%20Pitstop%20Engineer/docs/architecture/06-input-controller.md)
- [07. Configuration & Environment Reference](file:///d:/Browser/Projects/PERSONAL%20PROJECTS/Ai%20Pitstop%20Engineer/docs/architecture/07-config-and-setup.md)
- [08. Terminal UI & Tabbed Menu Architecture](file:///d:/Browser/Projects/PERSONAL%20PROJECTS/Ai%20Pitstop%20Engineer/docs/architecture/08-terminal-ui-navigation.md)

---

## 2. Refined Builder Technical Decisions

1. **Radio Channel Arbitration & State Machine**:
   - Centralized `RadioCoordinator` manages state transitions (`IDLE`, `LISTENING`, `THINKING`, `SPEAKING`, `ALERT_SPEAKING`).
   - Driver PTT has absolute preemption priority: pressing PTT immediately halts any active alert or speech (`sounddevice.stop()`).
   - Proactive alerts are permitted only when `RadioCoordinator.is_idle() == True` and `DriverSafetyGuard.is_safe() == True`.
2. **Audio Ducking Anti-Pumping**:
   - During driver interactions, `acc.exe` audio ducking is held engaged across the entire `LISTENING` -> `THINKING` -> `SPEAKING` cycle (~1.2s total), completely eliminating annoying volume pumping.
3. **Pure In-Memory Audio & MP3 Decoding**:
   - Uses `miniaudio>=1.59.0` (zero external FFmpeg requirement) to decode streaming Edge-TTS MP3 chunks to Float32 NumPy arrays in RAM in under 2ms.
4. **Stateful Edge-Triggered Proactive Alerts**:
   - Yellow flags, low fuel, and pit window alerts are edge-triggered (fired once on transition, re-armed only upon state change or cooldown) to prevent alert spam.
5. **Offline Telemetry Provider**:
   - `telemetry.py` includes a `mock_telemetry_enabled` mode allowing unit tests, desk demos, and query router testing without requiring ACC to be actively running.


---

## 2. Key Architecture Decisions Summary

1. **Hybrid Routing for Minimal Latency**:
   - Deterministic telemetry checks (tyre pressures, fuel, brake temps, lap times) execute locally via regex with 0ms LLM latency.
   - Deep strategic questions route to Groq Llama 3.3 70B with compact telemetry injection.
2. **Proactive Watcher & Safety Guard**:
   - Autonomous alerts (fuel, tyres, yellow flags, pit windows) are evaluated continuously.
   - Proactive speech is strictly held during heavy braking (`brake > 0.40`) or high cornering loads (`|lat_G| > 1.20`) until the straight.
   - Direct driver PTT queries bypass the safety guard and answer immediately.
3. **Windows Audio Ducking**:
   - `pycaw` automatically attenuates `acc.exe` to a configurable volume (default 35%) while radio communications are active, smoothly restoring full volume afterwards.
4. **Zero Disk I/O & DSP Radio Immersion**:
   - Microphones, TTS, and DSP run completely in RAM (`io.BytesIO`).
   - Narrowband Butterworth bandpass (300–3400 Hz), tanh saturation, subtle RF static, and synthetic squelch beeps produce an authentic pit radio experience.
5. **Flexible Controller Support**:
   - Wheels and gamepads supported via single button, chording (button combinations), or long-press via `pygame.joystick`.
   - Keyboard fallback key supported for desk testing.
   - Standalone CLI tester `tools/detect_wheel.py` provided for button discovery.
6. **Multi-Turn Rolling Memory & Bilingual Design**:
   - Rolling context (last 3-4 turns) with auto-flush on track change or 2 minutes of silence.
   - Configurable for English (`en-GB-RyanNeural`) or Indonesian (`id-ID-ArdiNeural`).
7. **Interactive Tabbed Console UI (Option B)**:
   - 5 dedicated tabs accessible via keys `[1]` through `[5]`:
     - `[1] Live Dashboard`: Real-time race monitor, tyres PSI/temp matrix, fuel laps, radio channel status.
     - `[2] Comms History`: Full radio transcript with STT/LLM latency breakdown and proactive alert log.
     - `[3] Pit Strategy Advisor`: Stint planner, fuel-to-add calculator, and pit window countdown.
     - `[4] Hardware & Diagnostics`: Live wheel button visualizer, mic RMS meter, and audio test squelch.
     - `[5] Settings & Hot-Reload`: Live language switcher (EN/ID), TTS voice selector, and `config.yaml` reloader.

---

## 3. Directory Layout to Create

```text
pitvoice-core/
├── .env.example
├── config.yaml
├── requirements.txt
├── tools/
│   └── detect_wheel.py
└── src/
    ├── __init__.py
    ├── config.py
    ├── telemetry.py
    ├── input_listener.py
    ├── audio_io.py
    ├── speech.py
    ├── engineer.py
    ├── proactive_watcher.py
    └── main.py
```
