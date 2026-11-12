# 01. System Overview & Architecture — PitVoice Pro

## 1. Executive Summary
**PitVoice Pro** is an autonomous, hybrid, low-latency AI Race Engineer designed specifically for Assetto Corsa Competizione (ACC) on Windows 10/11. The system bridges native game telemetry directly to a conversational audio interface running in the driver's headset.

Instead of a generic chatbot, PitVoice Pro operates on a specialized dual-path pipeline:
1. **Deterministic Fast Path (0ms LLM Latency)**: Local regex & telemetry evaluator for objective queries (tyres, fuel, temps, lap times).
2. **Cognitive Strategic Path (Groq Llama 3.3 70B)**: Deep race strategy, weather forecasts, pace analysis, and open-ended driver dialogue with real-time telemetry injection and multi-turn context.

---

## 2. High-Level Data Flow

```
+-----------------------------------------------------------------------------------+
|                        Assetto Corsa Competizione (ACC)                           |
|       Native Windows Shared Memory (`Physics`, `Graphics`, `Static`)              |
+-----------------------------------------+-----------------------------------------+
                                          |
                        Poll (20-50 Hz)   | (mmap / ctypes)
                                          v
                         +---------------------------------+
                         |      telemetry.py Hub           |
                         | - Raw struct unpacker           |
                         | - Derived metrics (PSI, Laps)   |
                         | - G-Force & Driver Load Monitor |
                         +---+-------------------------+---+
                             |                         |
            Telemetry Stream |        Live Metrics     | Telemetry Snapshot
                             v                         v
               +---------------------------+   +-------------------------------+
               |    proactive_watcher.py   |   |       engineer.py             |
               | - Pit window alerts       |   | - Hybrid Router (Regex vs LLM)|
               | - Critical fuel alarms    |   | - 0ms Fast Path Generator     |
               | - Tyre pressure window    |   | - Rolling Strategy Memory     |
               | - Driver Safety Guard     |   | - Groq Llama 3.3 Prompt       |
               +-------------+-------------+   +---------------+---------------+
                             |                                 |
           Autonomous Alert  | (When Safe on Straight)         | Response Text
                             \                                 /
                              \                               /
                               v                             v
                         +-----------------------------------------+
                         |              speech.py                  |
                         | - STT: Groq Whisper-large-v3-turbo      |
                         | - TTS: Edge-TTS (In-Memory MP3 Stream)  |
                         +--------------------+--------------------+
                                              |
                                     Raw PCM  | Audio Buffer
                                              v
                         +-----------------------------------------+
                         |             audio_io.py                 |
                         | - Windows Audio Ducking (`acc.exe`)     |
                         | - DSP Bandpass Filter (300-3400 Hz SOS) |
                         | - Tanh Soft-Clipping Saturation         |
                         | - Synthetic Radio Squelch / Mic Clicks  |
                         | - SoundDevice In-Memory Player          |
                         +--------------------+--------------------+
                                              |
                                              v
                                  [ Driver Radio Headset ]
```

---

## 3. Subsystem Breakdown

| Subsystem | Primary Module | Core Functionality |
| :--- | :--- | :--- |
| **Telemetry Engine** | `src/telemetry.py` | Connects to `Local\acpmf_*` shared memory via `mmap`/`ctypes`, parses ACC physics, graphics, and static pages, and computes derived racing metrics. |
| **Input Listener** | `src/input_listener.py` | Asynchronous Pygame listener for steering wheels/controllers supporting single buttons, button combinations (chording), long-press, and keyboard fallbacks. |
| **Audio & Ducking** | `src/audio_io.py` | In-memory mic recording, Windows audio attenuation of `acc.exe` via `pycaw`, 2nd-order Butterworth bandpass (300–3400 Hz), tanh saturation, and mic click generator. |
| **Speech Pipeline** | `src/speech.py` | In-memory Groq Whisper STT API integration and Edge-TTS streaming audio synthesis (RAM only). |
| **Hybrid Engineer** | `src/engineer.py` | Query router (local regex vs Groq Llama 3.3 70B), telemetry context builder, and rolling multi-turn strategy memory. |
| **Proactive Watcher** | `src/proactive_watcher.py` | Autonomous telemetry monitor evaluating alerts (fuel, tyres, flags) gated by the **Driver Safety Guard** during high cornering/braking G-loads. |
| **Orchestrator** | `src/main.py` | Central event-driven coordinator with a clean, low-overhead terminal dashboard. |
| **Diagnostic Tool** | `tools/detect_wheel.py` | Interactive CLI to inspect connected controllers, wheel names, axes, and button IDs. |

---

## 4. Concurrency & Radio Channel State Machine
To guarantee that the Autonomous Proactive Watcher never speaks over the driver or triggers audio collisions, the application operates around a centralized `RadioCoordinator`:

```
                       +----------------+
                       |     IDLE       |
                       +-------+--------+
                               |
               +---------------+---------------+
               |                               |
       Driver PTT Press            Proactive Alert Triggered
               v                   (Guard: Safe & Radio IDLE)
       +---------------+                       v
       |   LISTENING   |               +---------------+
       +-------+-------+               | ALERT_SPEAKING|
               |                       +-------+-------+
       Driver PTT Release                      |
               v                               | Finished Playback
       +---------------+                       v
       |   THINKING    |               +---------------+
       | (Hold Ducking)|               |     IDLE      |
       +-------+-------+               +---------------+
               |
        TTS Synthesis Complete
               v
       +---------------+
       |   SPEAKING    |
       +-------+-------+
               | Finished Playback
               v
       +---------------+
       |     IDLE      |
       +---------------+
```

### State Machine Rules:
1. **Driver Priority (Preemption / Barge-In)**:
   - When Driver PTT is pressed in ANY state (`ALERT_SPEAKING`, `SPEAKING`), the system executes immediate preemption: `sounddevice.stop()`, cancels the pending alert, transitions instantly to `LISTENING`.
2. **Audio Ducking Continuity (Anti-Pumping)**:
   - During driver interactions (`LISTENING` -> `THINKING` -> `SPEAKING`), game audio ducking remains continuously engaged until `SPEAKING` finishes. This eliminates distracting volume pumping during LLM inference.
3. **Proactive Alert Gating**:
   - Proactive alerts require BOTH `DriverSafetyGuard.is_safe() == True` AND `RadioCoordinator.state == IDLE`.

