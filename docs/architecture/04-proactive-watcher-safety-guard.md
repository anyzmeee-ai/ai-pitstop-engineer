# 04. Proactive Watcher & Driver Safety Guard — PitVoice Pro

## 1. Overview
A true race engineer does not wait to be spoken to when urgent race situations develop. The **Autonomous Proactive Event Watcher** monitors live telemetry in the background and speaks unprompted when critical events occur. 

However, in sim racing, delivering voice communications at the wrong split second (e.g., at the 150m braking marker or mid-apex in Eau Rouge) will cause the driver to crash. The **Driver Safety Guard** ensures proactive voice transmissions are only dispatched when the car is stable on a straight.

---

## 2. Event Watcher Triggers & Edge-Triggered Lifecycle

All proactive events are **statefully edge-triggered** to prevent repetitive spam during long session conditions:

| Event Type | Priority Tier | State Transition (Edge) Trigger | Cooldown / Reset Condition | Example Engineer Transmission |
| :--- | :--- | :--- | :--- | :--- |
| **Yellow Flag** | Critical / Immediate | `flag` changes from non-2 to `2` (Rising edge) | Re-arms only when flag returns to `0` (Green) | *"Yellow flag, yellow flag ahead. Watch for incidents."* |
| **Critical Fuel** | Critical / Immediate | `laps_remaining <= 1.5` and previous `> 1.5` | Re-arms only upon refueling in pit | *"Box this lap, box this lap. Fuel is critical."* |
| **Low Fuel Warning** | Warning / Routine | `laps_remaining <= 3.0` and previous `> 3.0` | 120s cooldown or lap transition | *"Fuel notice: roughly 3 laps of fuel remaining."* |
| **Pit Window Open** | Strategy / Routine | Transition into active pit window (`pit_state: CLOSED -> OPEN`) | Fires once per session | *"Pit window is open. Plan your stop."* |
| **Pit Window Closing** | Warning / Routine | Transition into last 2 minutes (`pit_state: OPEN -> CLOSING`) | Fires once per session | *"Pit window closes in two minutes. Box now if required."* |
| **Tyres Out of Window** | Condition / Routine | Tyre PSI exits $[26.5, 27.8]$ sustained for $> 10$s | 90s cooldown; re-arms when tyres re-enter window | *"Watch the pressures, rears are getting too hot."* |

---

## 3. Driver Safety Guard & Radio Channel Interlocking

### 3.1. Physical State & Radio Channel Detection
An alert is dispatched to TTS **only when ALL of the following criteria are met**:
1. **Radio Channel Idle**: `RadioCoordinator.is_idle() == True` (driver is not currently speaking, thinking, or receiving a response).
2. **Vehicle Stable**:
   $$\text{IsSafe} = (\text{brake} < 0.10) \land (|\text{lateral\_G}| < 0.80) \quad \text{sustained for } \ge 500\text{ ms}$$

### 3.2. Alert Preemption & Interruption Handling
- If a proactive alert is playing and the driver presses the PTT button:
  - Playback is immediately halted (`sounddevice.stop()`).
  - The interrupted alert is discarded (marked as acknowledged).
  - The driver's incoming transmission is granted exclusive channel access.

