# 07. Configuration & Environment Reference — PitVoice Pro

## 1. Directory Structure

```text
pitvoice-core/
├── .env.example
├── .env                  # Secrets (GROQ_API_KEY)
├── config.yaml           # Master application configuration
├── requirements.txt      # Python dependencies
├── tools/
│   └── detect_wheel.py   # Standalone wheel button index detector
└── src/
    ├── __init__.py
    ├── config.py         # Config loader & validator
    ├── telemetry.py      # ACC Shared Memory reader & metrics hub
    ├── input_listener.py # Pygame wheel/controller & keyboard listener
    ├── audio_io.py       # In-memory mic, pycaw ducking, & DSP radio filter
    ├── speech.py         # In-memory Groq Whisper STT & Edge-TTS synthesis
    ├── engineer.py       # Hybrid query router & Groq Llama 3.3 engine
    ├── proactive_watcher.py # Autonomous watcher & Driver Safety Guard
    └── main.py           # Orchestrator & clean terminal UI
```

---

## 2. Master `config.yaml` Schema

```yaml
app:
  name: "PitVoice Pro"
  language: "en"             # "en" (English) or "id" (Indonesian)
  log_level: "INFO"          # DEBUG, INFO, WARNING, ERROR

telemetry:
  poll_rate_hz: 30           # Shared memory polling frequency (20 - 50 Hz)
  acc_shared_memory_dir: ""  # Empty uses standard Windows Shared Memory
  mock_telemetry_enabled: false # When true, generates realistic synthetic telemetry for offline testing
  gt3_dry_window_min_psi: 26.8
  gt3_dry_window_max_psi: 27.3

safety_guard:
  enabled: true
  brake_threshold: 0.40      # Suppress proactive speech if brake > 40%
  lateral_g_threshold: 1.20  # Suppress proactive speech if lateral G > 1.2G
  stability_duration_ms: 500 # Must be stable on straight for 500ms before speaking

proactive_watcher:
  enabled: true
  eval_interval_ms: 500
  low_fuel_warning_laps: 3.0
  critical_fuel_laps: 1.5
  routine_alert_cooldown_s: 90
  pit_window_alerts_enabled: true
  yellow_flag_alerts_enabled: true

input:
  device_index: 0
  device_name_pattern: ""    # Empty = auto-select device_index
  mode: "single"             # "single", "chord", or "long_press"
  ptt_button_index: 0
  ptt_chord_buttons: [0, 1]  # Used when mode: "chord"
  long_press_duration_ms: 250
  keyboard_fallback_enabled: true
  keyboard_ptt_key: "space"

audio:
  input_device_index: null   # null = default Windows recording device
  output_device_index: null  # null = default Windows playback device
  recording_sample_rate: 16000
  playback_sample_rate: 24000
  min_speech_duration_s: 0.4
  
ducking:
  enabled: true
  target_process: "acc.exe"
  duck_volume: 0.35          # 35% volume during radio chatter
  ramp_down_ms: 80
  ramp_up_ms: 150
  release_hold_ms: 250

dsp:
  enabled: true
  bandpass_low_hz: 300
  bandpass_high_hz: 3400
  saturation_gain: 1.8
  mic_clicks_enabled: true
  radio_static_gain: 0.02    # Subtle background RF hiss

ai:
  groq_stt_model: "whisper-large-v3-turbo"
  groq_llm_model: "llama-3.3-70b-versatile"
  tts_voice_en: "en-GB-RyanNeural"
  tts_voice_id: "id-ID-ArdiNeural"
  max_tokens: 80
  temperature: 0.3
  history_max_turns: 4
  history_timeout_s: 120
```

---

## 3. Environment Variables (`.env`)

```ini
# Groq Cloud API Key (Required for STT and LLM)
GROQ_API_KEY=gsk_your_groq_api_key_here
```

---

## 4. Dependencies (`requirements.txt`)

```text
pyaccsharedmemory>=1.0.0
pygame>=2.5.0
sounddevice>=0.4.6
numpy>=1.24.0
scipy>=1.10.0
miniaudio>=1.59.0
edge-tts>=6.1.9
groq>=0.9.0
pyyaml>=6.0.1
python-dotenv>=1.0.0
pycaw>=20240210
comtypes>=1.2.0
colorama>=0.4.6
pynput>=1.7.6
```
