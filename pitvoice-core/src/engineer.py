"""
Hybrid Query Router, Rolling Dialogue Memory, and Race Engineer Intelligence Engine.
Zero-latency local regex evaluation + Groq Llama 3.3 70B deep reasoning.
"""

from dataclasses import dataclass
import re
import time
from typing import Dict, List, Optional, Tuple
from src.config import AppConfig
from src.speech import OFFLINE_RADIO_MESSAGE, is_network_offline_error
from src.telemetry import TelemetrySnapshot


@dataclass
class RoutingResult:
    is_local: bool
    response_text: str
    route_name: str


# ==============================================================================
# FAST-PATH HYBRID QUERY ROUTER (0ms LLM LATENCY)
# ==============================================================================

class HybridQueryRouter:
    """
    Evaluates driver queries locally using compiled regex patterns.
    Produces instantaneous natural language responses for deterministic telemetry data.
    """
    PATTERNS_EN = {
        "tyres": re.compile(r"\b(tyre|tyres|tire|tires|pressure|pressures)\b", re.IGNORECASE),
        "fuel": re.compile(r"\b(fuel|petrol|gas|liters|laps left|remaining)\b", re.IGNORECASE),
        "brakes": re.compile(r"\b(brake|brakes|brake temp|brake temps|disc)\b", re.IGNORECASE),
        "laps": re.compile(r"\b(lap time|last lap|best lap|current lap|pace)\b", re.IGNORECASE),
        "position": re.compile(r"\b(position|place|p\d|what place|standing)\b", re.IGNORECASE),
        "gap": re.compile(r"\b(gap ahead|gap behind|delta ahead|interval)\b", re.IGNORECASE),
        "box": re.compile(r"\b(box now|box this lap|confirm box)\b", re.IGNORECASE),
    }

    PATTERNS_ID = {
        "tyres": re.compile(r"\b(ban|tekanan|tekanan ban|kondisi ban|tyre|tyres)\b", re.IGNORECASE),
        "fuel": re.compile(r"\b(bensin|fuel|sisa bensin|liter|bahan bakar)\b", re.IGNORECASE),
        "brakes": re.compile(r"\b(rem|suhu rem|temperatur rem|brake)\b", re.IGNORECASE),
        "laps": re.compile(r"\b(waktu lap|lap terakhir|lap terbaik|catatan waktu|lap time|pace)\b", re.IGNORECASE),
        "position": re.compile(r"\b(posisi|peringkat|urutan|position)\b", re.IGNORECASE),
        "gap": re.compile(r"\b(gap|jarak|selisih|depan|belakang|pemimpin|leader|interval)\b", re.IGNORECASE),
        "box": re.compile(r"\b(box sekarang|box lap ini|konfirmasi box)\b", re.IGNORECASE),
    }

    def route_and_evaluate(self, query: str, snap: TelemetrySnapshot, language: str = "en") -> Optional[RoutingResult]:
        """
        Attempts to match query against local fast-path intents.
        Returns RoutingResult if matched locally, or None if deep LLM reasoning is required.
        """
        clean_q = query.strip().lower()
        if not clean_q:
            return None

        primary_patterns = self.PATTERNS_ID if language == "id" else self.PATTERNS_EN
        secondary_patterns = self.PATTERNS_EN if language == "id" else self.PATTERNS_ID

        for patterns in [primary_patterns, secondary_patterns]:
            # 1. Tyres / Pressures
            if patterns["tyres"].search(clean_q):
                fl, fr, rl, rr = snap.tyres_psi
                if language == "id":
                    text = f"Tekanan ban: depan {fl:.1f} dan {fr:.1f}, belakang {rl:.1f} dan {rr:.1f} PSI. Kondisi optimal."
                else:
                    text = f"Tyre pressures are {fl:.1f}, {fr:.1f} on the front; {rl:.1f}, {rr:.1f} on the rear. All in the window."
                return RoutingResult(is_local=True, response_text=text, route_name="tyre_pressures")

            # 2. Fuel / Laps Remaining
            if patterns["fuel"].search(clean_q):
                liters = snap.fuel_liters
                laps = snap.laps_remaining
                if language == "id":
                    text = f"Sisa bahan bakar {liters:.1f} liter, perkiraan cukup untuk {laps:.1f} lap lagi."
                else:
                    text = f"You have {liters:.1f} liters remaining, that's roughly {laps:.1f} laps."
                return RoutingResult(is_local=True, response_text=text, route_name="fuel_remaining")

            # 3. Brake Temperatures
            if patterns["brakes"].search(clean_q):
                fl_b, fr_b, rl_b, rr_b = snap.brake_temps
                if language == "id":
                    text = f"Temperatur rem: depan {fl_b:.0f} dan {fr_b:.0f} derajat, belakang {rl_b:.0f} dan {rr_b:.0f} derajat. Aman."
                else:
                    text = f"Brakes look good. Fronts at {fl_b:.0f} and {fr_b:.0f}, rears at {rl_b:.0f} and {rr_b:.0f} degrees."
                return RoutingResult(is_local=True, response_text=text, route_name="brake_temps")

            # 4. Lap Times
            if patterns["laps"].search(clean_q):
                last = snap.last_lap_time
                best = snap.best_lap_time
                if language == "id":
                    text = f"Waktu lap terakhir kamu {last}, lap terbaik sesi ini {best}."
                else:
                    text = f"Last lap was a {last}. Best is {best}."
                return RoutingResult(is_local=True, response_text=text, route_name="lap_times")

            # 5. Position & Standing
            if patterns["position"].search(clean_q):
                pos = snap.position
                lap = snap.completed_laps
                tot = snap.total_laps
                if language == "id":
                    text = f"Kamu saat ini di posisi P{pos}. Lap {lap} dari {tot}."
                else:
                    text = f"You are currently P{pos}. Lap {lap} of {tot}."
                return RoutingResult(is_local=True, response_text=text, route_name="race_position")

            # 6. Gap / Interval
            if patterns["gap"].search(clean_q):
                ahead = snap.gap_ahead
                behind = snap.gap_behind
                if "belakang" in clean_q or "behind" in clean_q:
                    if language == "id":
                        text = f"Selisih dengan mobil di belakang sekitar {behind:.2f} detik. Pertahankan ritme balap."
                    else:
                        text = f"Gap to the car behind is {behind:.2f} seconds. Maintain this rhythm."
                elif "depan" in clean_q or "ahead" in clean_q or "leader" in clean_q or "pemimpin" in clean_q:
                    if language == "id":
                        text = f"Selisih jarak ke pemimpin di depan {ahead:.2f} detik. Pace kamu kompetitif."
                    else:
                        text = f"Gap to the car ahead is {ahead:.2f} seconds. Good pace."
                else:
                    if language == "id":
                        text = f"Gap ke depan {ahead:.2f} detik, gap ke belakang {behind:.2f} detik."
                    else:
                        text = f"Gap ahead is {ahead:.2f} seconds, gap behind is {behind:.2f} seconds."
                return RoutingResult(is_local=True, response_text=text, route_name="gap_interval")

            # 7. Box / Pit Strategy
            if patterns["box"].search(clean_q):
                pw = snap.pit_window_status
                laps = snap.laps_remaining
                if pw == "OPEN":
                    if language == "id":
                        text = f"Box lap ini konfirm. Pit window sedang terbuka, kru ban dan bensin sudah siap."
                    else:
                        text = f"Box confirm this lap. Pit window is open, crew is ready."
                else:
                    if language == "id":
                        text = f"Tetap out di lintasan. Sisa bahan bakar masih {laps:.1f} lap. Jendela pit {pw.lower()}."
                    else:
                        text = f"Stay out, pit window is {pw.lower()}. Fuel is good for {laps:.1f} laps."
                return RoutingResult(is_local=True, response_text=text, route_name="box_strategy")

        # Unmatched -> route to Groq Cloud LLM
        return None


# ==============================================================================
# ROLLING DIALOGUE MEMORY
# ==============================================================================

class RollingDialogueMemory:
    """
    Maintains a sliding history of the last N turns.
    Flushes automatically after inactivity timeout or session reset.
    """
    def __init__(self, max_turns: int = 4, timeout_s: float = 120.0):
        self.max_turns = max_turns
        self.timeout_s = timeout_s
        self.turns: List[Dict[str, str]] = []
        self._last_active_time = time.time()

    def add_turn(self, driver_msg: str, engineer_msg: str):
        self.check_timeout()
        self.turns.append({"driver": driver_msg, "engineer": engineer_msg})
        if len(self.turns) > self.max_turns:
            self.turns.pop(0)
        self._last_active_time = time.time()

    def check_timeout(self):
        if (time.time() - self._last_active_time) > self.timeout_s:
            self.flush()

    def flush(self):
        self.turns.clear()
        self._last_active_time = time.time()

    def get_context_prompt(self) -> str:
        self.check_timeout()
        if not self.turns:
            return "No previous dialogue in this stint."
        lines = []
        for turn in self.turns:
            lines.append(f"Driver: \"{turn['driver']}\"")
            lines.append(f"Engineer: \"{turn['engineer']}\"")
        return "\n".join(lines)


# ==============================================================================
# RACE ENGINEER REASONING ENGINE
# ==============================================================================

class RaceEngineer:
    """
    Central race engineer intelligence coordinator.
    Routes between local fast-path regex evaluator and Groq Llama 3.3 70B reasoning.
    """
    def __init__(self, config: AppConfig):
        self.config = config
        self.router = HybridQueryRouter()
        self.memory = RollingDialogueMemory(
            max_turns=config.ai.history_max_turns,
            timeout_s=config.ai.history_timeout_s
        )
        self._groq_client = None
        if config.ai.groq_api_key:
            try:
                from groq import Groq
                try:
                    self._groq_client = Groq(api_key=config.ai.groq_api_key, timeout=6.0, max_retries=0)
                except TypeError:
                    self._groq_client = Groq(api_key=config.ai.groq_api_key)
            except Exception:
                self._groq_client = None

    def _build_system_prompt(self, snap: TelemetrySnapshot, language: str, engineer_name: str = "Alex", driver_name: str = "Driver") -> str:
        fl_p, fr_p, rl_p, rr_p = snap.tyres_psi
        fl_t, fr_t, rl_t, rr_t = snap.tyres_temp
        fl_b, fr_b, rl_b, rr_b = snap.brake_temps

        lang_instruction = "Respond strictly in Bahasa Indonesia." if language == "id" else "Respond strictly in English."

        return f"""Your name is {engineer_name}. You are {driver_name}'s personal, elite, calm GT3 race engineer on the pit wall communicating via team radio.
Always stay in character as {engineer_name}. Address the driver as {driver_name} naturally when appropriate.
If {driver_name} calls your name ("{engineer_name}", "Hey {engineer_name}", etc.), acknowledge naturally in character as {engineer_name} (e.g. "Copy {driver_name}, {engineer_name} here, go ahead.").
Keep your response strictly under 2 concise, clear sentences. Be direct, authoritative, and realistic.
Never use markdown, asterisks, bullet points, or emojis (audio output only).
{lang_instruction}

CURRENT CAR & RACE TELEMETRY:
- Car: {snap.car_model} at {snap.track}
- Position: P{snap.position} | Lap: {snap.completed_laps}/{snap.total_laps} | Speed: {snap.speed_kmh:.0f} km/h (Gear {snap.gear})
- Last Lap: {snap.last_lap_time} | Best: {snap.best_lap_time}
- Fuel: {snap.fuel_liters:.1f} L (Est. {snap.laps_remaining:.1f} laps remaining at {snap.fuel_per_lap:.2f} L/lap)
- Tyre Pressures (PSI): FL {fl_p:.1f}, FR {fr_p:.1f}, RL {rl_p:.1f}, RR {rr_p:.1f} (Optimal GT3 dry: 26.8-27.3)
- Tyre Temps (°C): FL {fl_t:.0f}, FR {fr_t:.0f}, RL {rl_t:.0f}, RR {rr_t:.0f}
- Brake Temps (°C): FL {fl_b:.0f}, FR {fr_b:.0f}, RL {rl_b:.0f}, RR {rr_b:.0f}
- Gaps: Ahead +{snap.gap_ahead:.1f}s, Behind -{snap.gap_behind:.1f}s
- In Pit: {snap.is_in_pit} | Flag Code: {snap.flag}

RECENT RADIO DIALOGUE:
{self.memory.get_context_prompt()}
"""

    def process_query(self, query: str, snap: TelemetrySnapshot, engineer_name: str = "Alex", driver_name: str = "Driver") -> Tuple[str, bool, dict]:
        """
        Processes a driver query.
        Returns: (response_text, is_local_fast_path, stats_dict)
        """
        start_time = time.time()
        language = self.config.app.language
        eng_name = (engineer_name or "Alex").strip()
        drv_name = (driver_name or "Driver").strip()

        # 0. Check if driver is directly calling/greeting the engineer by name
        q_clean = re.sub(r"[^\w\s]", "", query.lower()).strip()
        eng_lower = eng_name.lower()
        name_call_patterns = (
            rf"^(?:hey|hi|hello|halo|yo|oi)?\s*{re.escape(eng_lower)}(?:\s+(?:are you there|you there|copy|radio check|cek|masuk))?$",
            rf"^{re.escape(eng_lower)}\s+(?:here|over)$",
        )
        if any(re.match(p, q_clean) for p in name_call_patterns):
            latency_ms = (time.time() - start_time) * 1000.0
            if language == "id":
                reply = f"Masuk {drv_name}, ini {eng_name} di pit wall. Silakan."
            else:
                reply = f"Copy {drv_name}, {eng_name} here on the pit wall. Loud and clear, go ahead."
            self.memory.add_turn(query, reply)
            return reply, True, {
                "route": "local_fast_path",
                "route_name": "engineer_roleplay_ack",
                "latency_ms": round(latency_ms, 1),
            }

        # 1. Try local fast-path regex evaluator (0ms LLM latency, 0 tokens)
        local_result = self.router.route_and_evaluate(query, snap, language=language)
        if local_result is not None:
            latency_ms = (time.time() - start_time) * 1000.0
            self.memory.add_turn(query, local_result.response_text)
            return local_result.response_text, True, {
                "route": "local_fast_path",
                "route_name": local_result.route_name,
                "latency_ms": round(latency_ms, 1),
            }

        # 2. Deep Cognitive Path via Groq Llama 3.3 70B
        if not self._groq_client:
            fallback = f"Copy that {drv_name}, {eng_name} here. Telemetry is reading normal, keep pushing." if language == "en" else f"Dimengerti {drv_name}, ini {eng_name}. Telemetri normal, terus memacu."
            self.memory.add_turn(query, fallback)
            return fallback, False, {"route": "groq_offline_fallback", "latency_ms": 0.0}

        try:
            system_prompt = self._build_system_prompt(snap, language=language, engineer_name=eng_name, driver_name=drv_name)
            model_to_use = self.config.ai.groq_llm_model
            completion = self._groq_client.chat.completions.create(
                model=model_to_use,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": query},
                ],
                max_tokens=self.config.ai.max_tokens,
                temperature=self.config.ai.temperature,
            )
            response_text = completion.choices[0].message.content.strip()
            # Clean any stray markdown
            response_text = re.sub(r"[\*#_`]", "", response_text)

            latency_ms = (time.time() - start_time) * 1000.0
            self.memory.add_turn(query, response_text)
            return response_text, False, {
                "route": f"groq_{model_to_use}",
                "latency_ms": round(latency_ms, 1),
            }
        except Exception as e:
            if is_network_offline_error(e):
                return OFFLINE_RADIO_MESSAGE, False, {
                    "route": "groq_offline",
                    "offline": True,
                    "error": str(e),
                    "latency_ms": 0.0,
                }
            # Fallback to qwen/qwen3.8-27b if primary failed cleanly while online
            try:
                completion = self._groq_client.chat.completions.create(
                    model="qwen/qwen3.8-27b",
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": query},
                    ],
                    max_tokens=self.config.ai.max_tokens,
                    temperature=self.config.ai.temperature,
                )
                response_text = completion.choices[0].message.content.strip()
                response_text = re.sub(r"[\*#_`]", "", response_text)
                latency_ms = (time.time() - start_time) * 1000.0
                self.memory.add_turn(query, response_text)
                return response_text, False, {
                    "route": "groq_fallback_qwen",
                    "latency_ms": round(latency_ms, 1),
                }
            except Exception as e2:
                if is_network_offline_error(e2):
                    return OFFLINE_RADIO_MESSAGE, False, {
                        "route": "groq_offline",
                        "offline": True,
                        "error": str(e2),
                        "latency_ms": 0.0,
                    }
                err_msg = "Radio interference, repeat message." if language == "en" else "Ada gangguan radio, tolong ulangi."
                return err_msg, False, {"route": "groq_error", "error": str(e2), "latency_ms": 0.0}
