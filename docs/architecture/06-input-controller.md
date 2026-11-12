# 06. Input & Controller Subsystem — PitVoice Pro

## 1. Overview
In sim racing cockpits, drivers use diverse hardware: high-end direct-drive wheels (Simucube, Fanatec, Moza, Asetek), entry-level wheels (Logitech G29/G923, Thrustmaster T300), or standard gamepad controllers.

The **Input Subsystem** (`src/input_listener.py`) captures hardware events in the background without stealing Windows window focus from ACC.

---

## 2. Input Modes & Features

### 2.1. Single Button PTT
- Simplest configuration: holds a dedicated button (e.g. Button 6 on wheel rim) to transmit.
- Push down -> Begin recording, duck game volume.
- Release -> Stop recording, trigger STT and processing pipeline.

### 2.2. Button Chording (Combinations)
- High-end GT3 wheel buttons are scarce and often mapped to ABS, TC, flash headlights, and wipers.
- Chording allows combining two buttons (e.g. `[Button 4, Button 5]`) or a modifier + button to activate PTT.
- PTT triggers only when all designated chord buttons are simultaneously depressed.

### 2.3. Long-Press Activation
- Prevents accidental triggers from brief brush-bys during heavy counter-steering.
- Configurable threshold (default: 200ms). If released before the threshold, the event is discarded as a mis-click.

### 2.4. Keyboard Fallback
- Enables bench development, desk testing, and telemetry replay analysis without requiring sim hardware.
- Configurable key (default: `Space` or `R`).

---

## 3. Diagnostic Tool: `tools/detect_wheel.py`

To eliminate guesswork when mapping wheel buttons, `tools/detect_wheel.py` provides an interactive terminal tester:
1. Enumerates all connected devices with name, device index, and GUID.
2. Displays real-time button presses with highlighted indices:
   ```text
   ==============================================================
   PitVoice Pro - Hardware Wheel & Controller Diagnostic Tool
   ==============================================================
   Found 2 devices:
   [0] Fanatec ClubSport Steering Wheel Formula V2.5 (32 buttons, 4 axes)
   [1] vJoy Device (16 buttons, 2 axes)

   Monitoring Device [0]... Press any button on your wheel:
   [BUTTON PRESSED] Index: 11 (Name: Button 11) -> Set ptt_button_index: 11
   [BUTTON RELEASED] Index: 11
   ==============================================================
   ```
