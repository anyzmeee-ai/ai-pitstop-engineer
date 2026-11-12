# 03. Hybrid Query Router & Intelligence Pipeline — PitVoice Pro

## 1. Concept: Zero-Latency Hybrid Routing
In competitive sim racing, latency is critical. If a driver approaching Turn 1 asks *"What's my fuel?"*, waiting 1.5 seconds for a cloud LLM round-trip can mean missing the braking point. Furthermore, deterministic telemetry queries (fuel, tyre pressure, temperatures) require zero creative hallucination.

**PitVoice Pro** implements a **Hybrid Query Router**:
- **Fast Path (0ms LLM Latency, Local Template)**: Matches regex intent patterns and formats telemetry data directly into a concise natural language string for instant TTS synthesis.
- **Deep Cognitive Path (Groq Llama 3.3 70B)**: Complex, subjective, or strategic queries (*"Can I make it to the end without another pit stop?"*, *"My front left is slipping, should I adjust brake bias?"*) are dispatched to Groq Llama 3.3 with real-time telemetry context injection.

```
                     [ Driver Audio Input ]
                                |
                                v
                   [ Groq Whisper STT (RAM) ]
                                |
                         Transcribed Text
                                |
                                v
               +---------------------------------+
               |       Hybrid Query Router       |
               +----------------+----------------+
                                |
             +------------------+------------------+
             | Matches Pattern?                    |
            YES                                    NO
             v                                     v
+--------------------------+         +-------------------------------+
| Fast Path (Local Regex)  |         | Cognitive Path (Groq LLM 3.3) |
| - Tyre pressures         |         | - Pit strategy calculation    |
| - Fuel & laps remaining  |         | - Comparative pace analysis   |
| - Brake & engine temps   |         | - Handling advice & setup     |
| - Last / best lap times  |         | - Rolling dialogue memory     |
+------------+-------------+         +---------------+---------------+
             |                                       |
             | Instant Text Response                 | Strategic Text Response
             +------------------+--------------------+
                                |
                                v
                   [ Edge-TTS Synthesis Stream ]
```

---

## 2. Fast Path Intent Patterns (Bilingual EN / ID)

| Intent Category | English Patterns (Regex) | Indonesian Patterns (Regex) | Telemetry Values Read | Example Generated Output |
| :--- | :--- | :--- | :--- | :--- |
| **Tyre Pressures** | `(tyre\|tire) (press\|pressure\|pressures)` | `(tekanan\|kondisi) ban` | `wheelsPressure[0..3]` | *"Pressures are 27.1, 27.2 on the front; 27.0, 27.1 on the rear. All in the window."* |
| **Fuel Remaining** | `(how much\|what is the) fuel`, `fuel (left\|remaining)` | `(sisa\|berapa) (bensin\|fuel)` | `fuel`, `laps_remaining` | *"You have 18.4 liters remaining, that's roughly 6 laps."* |
| **Brake Temps** | `(brake\|brakes) (temp\|temps\|temperature)` | `(suhu\|temperatur) rem` | `brakeTemp[0..3]` | *"Brakes are good. Fronts at 480, rears at 420."* |
| **Lap Times** | `(last\|current\|best) lap`, `lap time` | `waktu lap`, `lap terakhir` | `lastTime`, `bestTime` | *"Last lap was a 1:48.24. Best is 1:47.91."* |
| **Race Position** | `(what is my\|current) position`, `what place` | `posisi (berapa\|sekarang)` | `position`, `completedLaps` | *"You're P4. Lap 12 of 25."* |

---

## 3. Cognitive Path Context Injection

When queries cannot be resolved locally, `src/engineer.py` constructs a compact telemetry state card injected into the system prompt:

```text
SYSTEM PROMPT:
You are an elite, calm GT3 race engineer communicating via team pit radio to your driver.
Keep all answers strictly under 2 concise sentences. Be direct, authoritative, and realistic.
Never use markdown, bullet points, or emojis (audio output only).
Language: {en or id}

CURRENT TELEMETRY SNAPSHOT:
- Car: {car_model} at {track}
- Position: P{position} | Lap: {completed_laps}/{total_laps}
- Last Lap: {last_lap} | Best: {best_lap}
- Fuel: {fuel_liters:.1f} L (Est. {laps_remaining:.1f} laps remaining | {fuel_per_lap:.2f} L/lap)
- Tyre Pressures (PSI): FL {fl_psi:.1f}, FR {fr_psi:.1f}, RL {rl_psi:.1f}, RR {rr_psi:.1f} (Optimal: 26.8-27.3)
- Tyre Temps (°C): FL {fl_temp:.0f}, FR {fr_temp:.0f}, RL {rl_temp:.0f}, RR {rr_temp:.0f}
- Brake Temps (°C): FL {fl_b_temp:.0f}, FR {fr_b_temp:.0f}, RL {rl_b_temp:.0f}, RR {rr_b_temp:.0f}
- Session Status: {session_type} | Flag: {flag_color}
- Pit Window: {pit_window_status}

CONVERSATION HISTORY (Last 3 Turns):
{recent_history}

DRIVER QUERY:
"{driver_query}"
```

---

## 4. Rolling Strategy Memory
- Preserves the last **3 to 4 turns** of driver queries and engineer responses.
- Allows natural conversational follow-ups:
  - *Driver*: "How are my tyre pressures?"
  - *Engineer*: "Pressures are 27.1, 27.2 front; 27.0, 27.1 rear."
  - *Driver*: "What about the temperatures?"
  - *Engineer (using history)*: "Core temps are looking good, fronts around 88 degrees, rears around 85."
- **Auto-Flush Criteria**:
  1. Elapsed radio silence > 120 seconds.
  2. Car enters pit lane or returns to garage.
  3. Session restarts or track changes.
