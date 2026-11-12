# 08. Terminal UI & Tabbed Menu Architecture — PitVoice Pro

## 1. Overview
PitVoice Pro utilizes **Option B: Tabbed Multi-View Console**, providing an interactive, rich terminal interface built with ANSI escape codes and `colorama`. It delivers clear visual feedback across 5 dedicated functional tabs navigable at any time via keyboard numbers `[1]`, `[2]`, `[3]`, `[4]`, `[5]`.

---

## 2. Tab Navigation & Menu Specifications

### Tab 1: `[1] Live Dashboard` (Race Monitor)
- **Purpose**: Real-time cockpit view while racing.
- **Header**:
  - App Name & Version (`PITVOICE PRO v1.0`).
  - Simulator Connection Status (`ACC: CONNECTED (LIVE)` vs `ACC: DISCONNECTED / STANDBY`).
  - Active Car Model, Track Name, and Weather Conditions.
- **Panels**:
  - **Tyres & Pressures Matrix**:
    - Front Left (FL), Front Right (FR), Rear Left (RL), Rear Right (RR).
    - Color-coded: Green (26.8–27.3 PSI), Blue (<26.8 PSI Cold), Red (>27.3 PSI Overheating).
    - Core temperatures (°C) and brake disc temperatures (°C).
  - **Race Telemetry**:
    - Speed (km/h), Current Gear, Engine RPM, ABS/TC levels.
    - Fuel remaining (liters), estimated laps remaining, fuel consumption per lap.
    - Position (P#), Current Lap / Total Laps, Last Lap Time, Best Lap Time.
  - **Radio Channel Status**:
    - Current State: `IDLE`, `LISTENING (PTT HELD)`, `THINKING...`, `SPEAKING (RADIO TX)`, `ALERT_SPEAKING`.
    - Safety Guard Status: `SAFE (Straight)` vs `HIGH LOAD (Cornering/Braking)`.
    - Audio Ducking: `ACTIVE (acc.exe at 35%)` vs `INACTIVE`.

---

### Tab 2: `[2] Comms History & Diagnostics` (Radio Log)
- **Purpose**: Complete transcript of voice interactions and autonomous alerts.
- **Panels**:
  - **Scrollable Radio Transcript Feed**:
    - Timestamped driver speech (STT transcription).
    - Timestamped engineer radio reply.
    - Routing tag: `[FAST PATH / REGEX 0ms]` or `[DEEP PATH / GROQ 70B]`.
    - Latency breakdown: `STT: 220ms | LLM: 480ms | TTS: 180ms | Total: 880ms`.
  - **Proactive Alerts History**:
    - Yellow flag triggers, low fuel warnings, pit window open/close alerts.
  - **Hotkeys**:
    - `[C]`: Clear radio log history.

---

### Tab 3: `[3] Pit Strategy & Fuel Advisor`
- **Purpose**: Race strategy calculation and endurance planning.
- **Panels**:
  - **Fuel Calculation**:
    - Fuel to add on next pit stop.
    - Safe stint length in laps and minutes.
    - Driver stint timer remaining (`driverStintTimeLeft`).
  - **Pit Window Tracker**:
    - Pit window open time, close time, and current countdown.
    - Status: `BEFORE WINDOW`, `WINDOW OPEN (BOX NOW)`, `WINDOW CLOSING`, `WINDOW CLOSED`.
  - **Tyre Compound Strategy**:
    - Current set compound, wear percentage, rain tyre recommendation.

---

### Tab 4: `[4] Hardware & Audio Diagnostics`
- **Purpose**: Pre-race cockpit and device verification.
- **Panels**:
  - **Controller / Wheel Inspector**:
    - Detected device name and GUID.
    - Live button press visualizer (real-time button index highlights).
    - Configured PTT button / chording / long-press status.
  - **Audio Pipeline Meters**:
    - Microphone input level (RMS meter).
    - Speaker / headset output device status.
    - Game audio ducking test (`acc.exe` process detection & volume slider).
  - **Diagnostic Actions**:
    - `[T]`: Play test pit-radio transmission (synthesized squelch click + bandpass sample).
    - `[D]`: Test toggle audio ducking (attenuate/restore `acc.exe`).

---

### Tab 5: `[5] Settings & Live Hot-Reload`
- **Purpose**: Runtime configuration without restarting the application.
- **Panels**:
  - **Language Selector**: Toggle between English (`en`) and Indonesian (`id`).
  - **Voice Configuration**: Current TTS voice (`en-GB-RyanNeural` / `id-ID-ArdiNeural`).
  - **Safety Guard Settings**: Adjust brake threshold (default: 0.40) and lateral G threshold (default: 1.20).
  - **Ducking Level**: Adjust target volume percentage (default: 35%).
  - **Actions**:
    - `[R]`: Hot-reload `config.yaml` from disk.
    - `[L]`: Quick toggle language (EN <-> ID).

---

## 3. Global Hotkeys (Active in all Tabs)
- `[1] - [5]`: Switch active menu tab.
- `[Space]`: Keyboard PTT radio transmission (bench test).
- `[M]`: Toggle Mock Telemetry generator (offline test mode).
- `[Q]` or `[Ctrl+C]`: Safe shutdown and restore `acc.exe` volume.
