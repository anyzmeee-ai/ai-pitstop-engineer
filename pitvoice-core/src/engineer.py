"""
Hybrid Query Router, Spoken-Number Normalizer, Rolling 3-Turn Memory,
Style-Adaptive Race Engineer Engine, and Streaming Groq LLM (`llama-3.1-8b-instant`).
"""

from dataclasses import dataclass
import logging
import random
import re
import time
from typing import AsyncIterator, Dict, List, Optional, Tuple

import httpx

from src.config import AppConfig, get_active_voice_profile, normalize_engineer_style
from src.speech import OFFLINE_RADIO_MESSAGE, is_network_offline_error, split_speech_sentences
from src.telemetry import TelemetrySnapshot

logger = logging.getLogger("raceeng.engineer")


@dataclass
class RoutingResult:
    is_local: bool
    response_text: str
    route_name: str
    spoken_text: str = ""
    effective_style: str = "natural"


# ==============================================================================
# SPOKEN-NUMBER RADIO NORMALIZER (ENGLISH & INDONESIAN)
# ==============================================================================

_EN_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_EN_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")

_ID_ONES = (
    "nol", "satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "delapan", "sembilan",
    "sepuluh", "sebelas",
)


def _en_int_words(n: int) -> str:
    n = int(n)
    if n < 0:
        return "minus " + _en_int_words(-n)
    if n < 20:
        return _EN_ONES[n]
    if n < 100:
        t, r = divmod(n, 10)
        return _EN_TENS[t] if r == 0 else f"{_EN_TENS[t]}-{_EN_ONES[r]}"
    if n < 1000:
        h, r = divmod(n, 100)
        prefix = f"{_EN_ONES[h]} hundred"
        return prefix if r == 0 else f"{prefix} {_en_int_words(r)}"
    return str(n)


def _en_digit_seq(digits_str: str) -> str:
    clean = digits_str.rstrip("0") or "0"
    return " ".join(_EN_ONES[int(ch)] for ch in clean if ch.isdigit())


def _id_int_words(n: int) -> str:
    n = int(n)
    if n < 0:
        return "minus " + _id_int_words(-n)
    if n < 12:
        return _ID_ONES[n]
    if n < 20:
        return f"{_ID_ONES[n - 10]} belas"
    if n < 100:
        t, r = divmod(n, 10)
        prefix = f"{_ID_ONES[t]} puluh"
        return prefix if r == 0 else f"{prefix} {_ID_ONES[r]}"
    if n < 200:
        r = n - 100
        return "seratus" if r == 0 else f"seratus {_id_int_words(r)}"
    if n < 1000:
        h, r = divmod(n, 100)
        prefix = f"{_ID_ONES[h]} ratus"
        return prefix if r == 0 else f"{prefix} {_id_int_words(r)}"
    return str(n)


def _id_pair_or_digits(num_str: str) -> str:
    """Spoken Indonesian pit-radio two-digit / digit sequence (e.g. '27' -> 'dua tujuh')."""
    if len(num_str) == 2 and num_str[0] != "0":
        return f"{_ID_ONES[int(num_str[0])]} {_ID_ONES[int(num_str[1])]}"
    return " ".join(_ID_ONES[int(ch)] for ch in num_str if ch.isdigit())


def _id_digit_seq(digits_str: str) -> str:
    clean = digits_str.rstrip("0") or "0"
    return " ".join(_ID_ONES[int(ch)] for ch in clean if ch.isdigit())


def normalize_for_speech(text: str, language: str = "en") -> str:
    """
    Converts raw telemetry numbers, lap times, deltas, pressures, positions, and units
    into natural spoken pit-radio words before TTS synthesis.
    Applied identically to both Fast-Path replies and Groq LLM output.
    """
    raw = str(text or "")
    # Strip markdown/bullets cleanly
    out = re.sub(r"[\*#_`~]", "", raw)
    out = re.sub(r"\s+", " ", out).strip()
    if not out:
        return ""

    is_id = str(language or "en").strip().lower().startswith("id")

    # 1. Lap times: e.g. 1:48.320 -> "one forty-eight point three" / "satu empat delapan koma tiga"
    def _repl_lap(m: re.Match) -> str:
        mins = int(m.group(1))
        secs = int(m.group(2))
        frac = m.group(3)
        tenth = int(frac[0]) if frac else 0
        if is_id:
            m_str = _id_int_words(mins)
            s_str = _id_pair_or_digits(m.group(2)) if secs >= 10 else _id_digit_seq(m.group(2))
            return f"{m_str} {s_str} koma {_ID_ONES[tenth]}"
        sec_str = f"oh-{_EN_ONES[secs]}" if secs < 10 and secs > 0 else ("zero zero" if secs == 0 else _en_int_words(secs))
        return f"{_en_int_words(mins)} {sec_str} point {_EN_ONES[tenth]}"

    out = re.sub(r"\b(\d{1,2}):(\d{2})[.,](\d{1,3})\b", _repl_lap, out)

    # 2. Sub-second deltas/intervals: +0.4s / 0.4s -> "four tenths" / "nol koma empat detik"
    def _repl_subsec(m: re.Match) -> str:
        sign_ch = m.group(1) or ""
        frac = m.group(2)
        prefix = ("minus " if sign_ch == "-" else "")
        d = int(frac[0])
        if is_id:
            return f"{prefix}nol koma {_ID_ONES[d]} detik"
        unit = "tenth" if d == 1 else "tenths"
        return f"{prefix}{_EN_ONES[d]} {unit}"

    out = re.sub(r"([+-]?)\b0[.,]([1-9])0*\s*(?:s|sec|secs|second|seconds)\b", _repl_subsec, out, flags=re.IGNORECASE)

    # 3. General seconds >= 1: 1.3s -> "one point three" / "satu koma tiga detik"
    def _repl_secs(m: re.Match) -> str:
        sign_ch = m.group(1) or ""
        whole = int(m.group(2))
        frac = m.group(3)
        prefix = ("minus " if sign_ch == "-" else "")
        if is_id:
            if frac:
                return f"{prefix}{_id_int_words(whole)} koma {_id_digit_seq(frac)} detik"
            return f"{prefix}{_id_int_words(whole)} detik"
        if frac:
            return f"{prefix}{_en_int_words(whole)} point {_en_digit_seq(frac)}"
        return f"{prefix}{_en_int_words(whole)} second{'s' if whole != 1 else ''}"

    out = re.sub(
        r"([+-]?)\b(\d{1,3})(?:[.,](\d{1,2}))?\s*(?:s|sec|secs)\b",
        _repl_secs,
        out,
        flags=re.IGNORECASE,
    )

    # 4. Race positions: P4 -> "P-four" / "posisi empat"
    def _repl_pos(m: re.Match) -> str:
        pos_n = int(m.group(1))
        if is_id:
            return f"posisi {_id_int_words(pos_n)}"
        return f"P-{_en_int_words(pos_n)}"

    out = re.sub(r"\bP(\d{1,2})\b", _repl_pos, out)

    # 5. Tyre pressure: 27.1 PSI -> "twenty-seven point one" / "dua tujuh koma satu"
    def _repl_psi(m: re.Match) -> str:
        whole_str = m.group(1)
        frac = m.group(2)
        if is_id:
            base = _id_pair_or_digits(whole_str) if len(whole_str) == 2 else _id_int_words(int(whole_str))
            return f"{base} koma {_id_digit_seq(frac)}" if frac else base
        base = _en_int_words(int(whole_str))
        return f"{base} point {_en_digit_seq(frac)}" if frac else base

    out = re.sub(r"\b(\d{1,3})(?:[.,](\d{1,2}))?\s*PSI\b", _repl_psi, out, flags=re.IGNORECASE)

    # 6. Fuel liters: 18.5 L -> "eighteen point five liters" / "delapan belas koma lima liter"
    def _repl_liters(m: re.Match) -> str:
        whole = int(m.group(1))
        frac = m.group(2)
        if is_id:
            val_w = f"{_id_int_words(whole)} koma {_id_digit_seq(frac)}" if frac else _id_int_words(whole)
            return f"{val_w} liter"
        val_w = f"{_en_int_words(whole)} point {_en_digit_seq(frac)}" if frac else _en_int_words(whole)
        unit = "liter" if (whole == 1 and not frac) else "liters"
        return f"{val_w} {unit}"

    out = re.sub(r"\b(\d{1,3})(?:[.,](\d{1,2}))?\s*(?:L|liters?|litres?)\b", _repl_liters, out, flags=re.IGNORECASE)

    # 7. Temperatures: 98°C -> "ninety-eight degrees" / "sembilan puluh delapan derajat"
    def _repl_temp(m: re.Match) -> str:
        val = int(round(float(m.group(1))))
        if is_id:
            return f"{_id_int_words(val)} derajat"
        return f"{_en_int_words(val)} degrees"

    out = re.sub(r"\b(\d{1,3}(?:\.\d+)?)\s*(?:°\s*[Cc]|°)\b", _repl_temp, out)

    # 8. Remaining decimals: e.g. 27.1 -> "twenty-seven point one"
    def _repl_decimal(m: re.Match) -> str:
        whole = int(m.group(1))
        frac = m.group(2)
        if is_id:
            return f"{_id_int_words(whole)} koma {_id_digit_seq(frac)}"
        return f"{_en_int_words(whole)} point {_en_digit_seq(frac)}"

    out = re.sub(r"\b(\d{1,3})[.,](\d{1,2})\b", _repl_decimal, out)

    # 9. Standalone small integers (e.g. "2 laps", "98 degrees")
    def _repl_int(m: re.Match) -> str:
        val = int(m.group(1))
        if val > 999:
            return m.group(1)
        return _id_int_words(val) if is_id else _en_int_words(val)

    out = re.sub(r"\b(\d{1,3})\b", _repl_int, out)
    out = re.sub(r"\s+", " ", out).strip()
    return out


# ==============================================================================
# ENGINEER SPEAKING STYLE RESOLVER
# ==============================================================================

def resolve_effective_style(
    configured_style: Optional[str],
    snap: TelemetrySnapshot,
    *,
    is_llm: bool = False,
    spotter_last_active_ts: float = 0.0,
    now_ts: Optional[float] = None,
) -> str:
    """
    Resolves `'concise'`, `'natural'`, `'detailed'`, or `'adaptive'` (`Kombinasi`)
    into concrete `'concise'`, `'natural'`, or `'detailed'` for the current racing context.
    """
    norm = normalize_engineer_style(configured_style)
    if norm != "adaptive":
        return norm

    now = float(time.time() if now_ts is None else now_ts)
    gap_ahead = float(getattr(snap, "gap_ahead", 0.0) or 0.0)
    gap_behind = float(getattr(snap, "gap_behind", 0.0) or 0.0)
    completed_laps = int(getattr(snap, "completed_laps", 0) or 0)
    total_laps = int(getattr(snap, "total_laps", 0) or 0)
    session_type_id = int(getattr(snap, "session_type_id", -1) if getattr(snap, "session_type_id", None) is not None else -1)
    is_in_pit = bool(getattr(snap, "is_in_pit", False))

    tight_ahead = 0.0 < gap_ahead < 1.2
    tight_behind = 0.0 < gap_behind < 1.2
    spotter_hot = spotter_last_active_ts > 0.0 and (now - spotter_last_active_ts) <= 5.0
    qualifying = session_type_id == 1
    final_two_laps = total_laps > 0 and (total_laps - completed_laps) <= 2

    if tight_ahead or tight_behind or spotter_hot or qualifying or final_two_laps:
        return "concise"

    safe_cruising = (gap_ahead <= 0.0 or gap_ahead > 3.0) and (gap_behind <= 0.0 or gap_behind > 3.0)
    if session_type_id == 0 or is_in_pit or (is_llm and safe_cruising):
        return "detailed"

    return "natural"


# ==============================================================================
# FAST-PATH HYBRID QUERY ROUTER (0ms LLM LATENCY, NATURAL PIT-WALL RADIO)
# ==============================================================================

_OPEN_STRATEGY_RE = re.compile(
    r"\b(should i|would you|strategy|undercut|overcut|recommend|advise|why am i|why is|how can i|or stay out|haruskah|sebaiknya|strategi|kenapa|mengapa|bagaimana cara)\b",
    re.IGNORECASE,
)

_EN_OPENERS = ("Copy,", "Yeah,", "Understood,", "Copy that,")
_ID_OPENERS = ("Oke,", "Siap,", "Masuk,", "Dimengerti,")

_GRIP_DESC = {
    0: ("green", "masih hijau"),
    1: ("fast", "cepat"),
    2: ("optimum", "optimum"),
    3: ("greasy", "agak licin"),
    4: ("damp", "lembap"),
    5: ("wet", "basah"),
    6: ("flooded", "tergenang"),
}


class HybridQueryRouter:
    """
    Fast-Path local intent router using lightweight keyword/regex scoring.
    Builds varied, non-robotic pit-wall radio answers adapted to the active engineer style.
    """

    INTENT_PATTERNS: Dict[str, Tuple[re.Pattern, int]] = {
        "box": (
            re.compile(r"\b(box now|box this lap|confirm box|box sekarang|box lap ini|konfirmasi box|pit confirm)\b", re.IGNORECASE),
            10,
        ),
        "fuel": (
            re.compile(r"\b(fuel|petrol|gas|liter|liters|litres|laps left|enough fuel|bensin|bahan bakar|sisa bensin|konsumsi)\b", re.IGNORECASE),
            9,
        ),
        "tyres": (
            re.compile(r"\b(tyre|tyres|tire|tires|pressure|pressures|psi|tyre temp|tire temp|ban|tekanan|grip)\b", re.IGNORECASE),
            9,
        ),
        "health": (
            re.compile(r"\b(damage|aero|suspension|brake|brakes|brake temp|brake temps|disc|kerusakan|bodi|suspensi|rem|suhu rem)\b", re.IGNORECASE),
            9,
        ),
        "weather": (
            re.compile(r"\b(weather|rain|raining|track temp|road temp|air temp|ambient|cuaca|hujan|suhu aspal|suhu trek)\b", re.IGNORECASE),
            9,
        ),
        "session": (
            re.compile(r"\b(time left|how long|remaining time|session time|sisa waktu|berapa lama|waktu tersisa)\b", re.IGNORECASE),
            8,
        ),
        "gap": (
            re.compile(r"\b(gap|ahead|behind|leader|interval|jarak|selisih|depan|belakang|pemimpin)\b", re.IGNORECASE),
            8,
        ),
        "position": (
            re.compile(r"\b(position|place|standing|posisi|peringkat|urutan|p\d{1,2})\b", re.IGNORECASE),
            8,
        ),
        "laps": (
            re.compile(r"\b(lap time|last lap|best lap|current lap|pace|lap delta|delta|waktu lap|lap terakhir|lap terbaik|catatan waktu|waktu)\b", re.IGNORECASE),
            7,
        ),
    }

    def __init__(self, rng: Optional[random.Random] = None):
        self._rng = rng or random.Random()

    def _pick(self, seq) -> str:
        return self._rng.choice(list(seq))

    def _classify_intent(self, clean_q: str) -> Optional[str]:
        if _OPEN_STRATEGY_RE.search(clean_q):
            return None

        best_intent: Optional[str] = None
        best_score = 0
        for intent, (pattern, base_weight) in self.INTENT_PATTERNS.items():
            matches = pattern.findall(clean_q)
            if not matches:
                continue
            score = base_weight + len(matches) * 2
            # Disambiguate "fuel ... laps left" vs pure fuel / "lap delta" vs "gap"
            if intent == "fuel" and any(w in clean_q for w in ("fuel", "bensin", "enough fuel")):
                score += 5
            if intent == "laps" and any(w in clean_q for w in ("ahead", "behind", "gap", "depan", "belakang")):
                if "lap" not in clean_q:
                    score -= 4
            if score > best_score:
                best_score = score
                best_intent = intent
        return best_intent

    def _compose(
        self,
        core: str,
        *,
        tip: Optional[str],
        style: str,
        language: str,
    ) -> str:
        is_id = str(language or "en").strip().lower().startswith("id")
        if style == "concise":
            return core

        opener = self._pick(_ID_OPENERS if is_id else _EN_OPENERS)
        base = f"{opener} {core[0].lower() + core[1:] if len(core) > 1 else core}"
        if style == "detailed" and tip:
            return f"{base} {tip}"
        return base

    def _format_fuel(self, snap: TelemetrySnapshot, style: str, lang: str) -> str:
        liters = float(snap.fuel_liters)
        laps = float(snap.laps_remaining)
        burn = float(snap.fuel_per_lap)
        is_id = lang.startswith("id")
        if style == "concise":
            if is_id:
                return f"Bensin {liters:.1f} L, cukup {laps:.1f} lap."
            return f"{liters:.1f} L remaining, {laps:.1f} laps of fuel."
        if is_id:
            core = f"sisa bahan bakar {liters:.1f} L, perkiraan cukup {laps:.1f} lap lagi."
            tip = (
                f"Konsumsi rata-rata {burn:.2f} L per lap — harus hemat sedikit ke garis finis."
                if (snap.total_laps > 0 and laps < (snap.total_laps - snap.completed_laps))
                else f"Konsumsi rata-rata {burn:.2f} L per lap, masih aman."
            )
        else:
            core = f"you've got {liters:.1f} L in the tank, roughly {laps:.1f} laps of fuel."
            tip = (
                f"Burning {burn:.2f} L per lap — lift and coast a touch to stretch this stint."
                if (snap.total_laps > 0 and laps < (snap.total_laps - snap.completed_laps))
                else f"Burning {burn:.2f} L per lap, plenty of margin on this stint."
            )
        return self._compose(core, tip=tip, style=style, language=lang)

    def _format_tyres(self, snap: TelemetrySnapshot, style: str, lang: str) -> str:
        psis = [float(p) for p in (snap.tyres_psi or [27.0] * 4)[:4]]
        temps = [float(t) for t in (snap.tyres_temp or [85.0] * 4)[:4]]
        is_id = lang.startswith("id")
        corner_names_en = ("front left", "front right", "rear left", "rear right")
        corner_names_id = ("depan kiri", "depan kanan", "belakang kiri", "belakang kanan")

        avg_psi = sum(psis) / max(1, len(psis))
        hot_idx = max(range(4), key=lambda i: temps[i])
        hot_temp = temps[hot_idx]
        outlier_psi_idx = max(range(4), key=lambda i: abs(psis[i] - 27.05))
        psi_out = abs(psis[outlier_psi_idx] - 27.05) > 0.45

        if hot_temp >= 96.0:
            cname = corner_names_id[hot_idx] if is_id else corner_names_en[hot_idx]
            if is_id:
                core = f"ban {cname} mulai panas di {hot_temp:.0f}°C dengan tekanan {psis[hot_idx]:.1f} PSI."
                tip = f"Kurangi slip saat tikungan cepat agar suhu dan tekanan rata-rata {avg_psi:.1f} PSI tetap terjaga."
            else:
                core = f"{cname} tyre is running hot at {hot_temp:.0f}°C on {psis[hot_idx]:.1f} PSI."
                tip = f"Ease off slightly in the fast load corners; the rest sit nicely around {avg_psi:.1f} PSI."
        elif psi_out:
            cname = corner_names_id[outlier_psi_idx] if is_id else corner_names_en[outlier_psi_idx]
            p_val = psis[outlier_psi_idx]
            if is_id:
                core = f"tekanan ban {cname} agak melenceng di {p_val:.1f} PSI, rata-rata lainnya {avg_psi:.1f} PSI."
                tip = "Jaga jalur tetap bersih dua lap ke depan agar suhunya stabil."
            else:
                core = f"tyre pressure on the {cname} is drifting at {p_val:.1f} PSI, others around {avg_psi:.1f} PSI."
                tip = "Keep steering inputs smooth for two laps to bring that corner back into window."
        else:
            if style == "concise":
                if is_id:
                    return f"Tekanan ban rata-rata {avg_psi:.1f} PSI, semua aman."
                return f"Tyre pressures all good around {avg_psi:.1f} PSI."
            if is_id:
                core = f"keempat tekanan ban pas di kisaran {avg_psi:.1f} PSI dengan suhu {sum(temps)/4.0:.0f}°C."
                tip = "Grip terlihat konsisten, terus jaga ritme pengereman dan traksi."
            else:
                core = f"all four tyre pressures are right in the window around {avg_psi:.1f} PSI."
                tip = f"Core temps average {sum(temps)/4.0:.0f}°C, grip looks very consistent."
        return self._compose(core, tip=tip, style=style, language=lang)

    def _format_health(self, clean_q: str, snap: TelemetrySnapshot, style: str, lang: str) -> Tuple[str, str]:
        is_id = lang.startswith("id")
        dmg = list(getattr(snap, "car_damage", None) or [0.0] * 5)
        max_dmg = max((float(x) for x in dmg), default=0.0)
        brakes = [float(b) for b in (snap.brake_temps or [450.0] * 4)[:4]]
        front_brk = (brakes[0] + brakes[1]) / 2.0
        rear_brk = (brakes[2] + brakes[3]) / 2.0

        asking_damage = any(w in clean_q for w in ("damage", "aero", "suspension", "kerusakan", "bodi", "suspensi"))
        if asking_damage or (max_dmg > 0.5 and "brake" not in clean_q and "rem" not in clean_q):
            if max_dmg <= 0.5:
                core = "mobil bersih tanpa kerusakan bodi atau aero." if is_id else "car looks clean, zero aero or suspension damage."
                tip = (
                    f"Suhu rem depan di {front_brk:.0f}°C, semua sistem sehat."
                    if is_id else f"Brakes are happy too, sitting around {front_brk:.0f}°C on the fronts."
                )
            else:
                core = (
                    f"terdeteksi sedikit kerusakan bodi sekitar {max_dmg:.0f}%, keseimbangan masih terkendali."
                    if is_id else f"picking up minor aero damage around {max_dmg:.0f}%, watch front turn-in."
                )
                tip = "Sesuaikan titik pengereman sedikit lebih awal." if is_id else "Give yourself a touch more margin into heavy braking."
            return self._compose(core, tip=tip, style=style, language=lang), "car_health"

        max_brk = max(brakes)
        if max_brk >= 720.0:
            core = (
                f"suhu rem depan tinggi di {front_brk:.0f}°C, kurangi beban rem mendadak."
                if is_id else f"front brakes are running warm at {front_brk:.0f}°C, move bias back a click."
            )
            tip = "Biarkan pendinginan tambahan di trek lurus." if is_id else "Give them a breath on the next straight."
        else:
            if style == "concise":
                txt = f"Rem normal {front_brk:.0f}°C." if is_id else f"Brakes healthy around {front_brk:.0f}°C."
                return txt, "brake_temps"
            core = (
                f"suhu rem normal, depan sekitar {front_brk:.0f}°C dan belakang {rear_brk:.0f}°C."
                if is_id else f"brakes look solid, averaging {front_brk:.0f}°C up front and {rear_brk:.0f}°C rear."
            )
            tip = "Daya henti konsisten, aman untuk late braking." if is_id else "Bite is consistent, feel free to push the braking zones."
        return self._compose(core, tip=tip, style=style, language=lang), "brake_temps"

    def _format_laps(self, snap: TelemetrySnapshot, style: str, lang: str) -> str:
        is_id = lang.startswith("id")
        last = snap.last_lap_time or "--:--.---"
        best = snap.best_lap_time or "--:--.---"
        if style == "concise":
            if is_id:
                return f"Lap terakhir {last}, terbaik {best}."
            return f"Last lap {last}, best {best}."
        if is_id:
            core = f"lap terakhir kamu {last}, dengan catatan terbaik {best}."
            tip = "Konsistensi pace sudah bagus, fokus di apex keluar tikungan."
        else:
            core = f"last lap was a {last}, with a session best of {best}."
            tip = "Pace is right on target — keep carrying minimum speed through the exits."
        return self._compose(core, tip=tip, style=style, language=lang)

    def _format_position(self, snap: TelemetrySnapshot, style: str, lang: str) -> str:
        is_id = lang.startswith("id")
        pos = int(snap.position or 0)
        lap = int(snap.completed_laps or 0)
        tot = int(snap.total_laps or 0)
        if style == "concise":
            return f"P{pos}, lap {lap}." if is_id else f"Currently P{pos}, lap {lap}."
        if is_id:
            core = f"kamu sekarang di P{pos}, lap {lap}" + (f" dari {tot}." if tot > 0 else ".")
            tip = f"Gap ke depan {snap.gap_ahead:.1f}s dan belakang {snap.gap_behind:.1f}s."
        else:
            core = f"you are P{pos} on track, lap {lap}" + (f" of {tot}." if tot > 0 else ".")
            tip = f"Car ahead is {snap.gap_ahead:.1f}s up the road, {snap.gap_behind:.1f}s behind."
        return self._compose(core, tip=tip, style=style, language=lang)

    def _format_gap(self, clean_q: str, snap: TelemetrySnapshot, style: str, lang: str) -> str:
        is_id = lang.startswith("id")
        ahead = float(snap.gap_ahead or 0.0)
        behind = float(snap.gap_behind or 0.0)
        if "belakang" in clean_q or "behind" in clean_q:
            if style == "concise":
                return f"Gap belakang {behind:.1f}s." if is_id else f"{behind:.1f}s behind."
            core = f"jarak mobil di belakang {behind:.1f}s." if is_id else f"car behind is {behind:.1f}s back."
            tip = "Pertahankan ritme, mereka belum masuk zona slipstream." if (behind > 1.2 and not is_id) else (
                "Jaga garis defensif di tikungan lambat." if is_id else "Watch your mirrors into Turn one, stay tidy."
            )
            return self._compose(core, tip=tip, style=style, language=lang)
        if "depan" in clean_q or "ahead" in clean_q or "leader" in clean_q or "pemimpin" in clean_q:
            if style == "concise":
                return f"Gap depan {ahead:.1f}s." if is_id else f"{ahead:.1f}s ahead."
            core = f"jarak ke mobil depan {ahead:.1f}s." if is_id else f"gap to the car ahead is {ahead:.1f}s."
            tip = "Terus tekan di sektor akhir." if is_id else "Keep pushing, you're reeling them in cleanly."
            return self._compose(core, tip=tip, style=style, language=lang)
        if style == "concise":
            return f"Depan {ahead:.1f}s, belakang {behind:.1f}s." if is_id else f"Ahead {ahead:.1f}s, behind {behind:.1f}s."
        core = f"jarak ke depan {ahead:.1f}s, belakang {behind:.1f}s." if is_id else f"gap ahead is {ahead:.1f}s, gap behind is {behind:.1f}s."
        tip = "Cukup aman untuk fokus ke racing line bersih." if is_id else "Clean air around you — just hit your marks."
        return self._compose(core, tip=tip, style=style, language=lang)

    def _format_weather(self, snap: TelemetrySnapshot, style: str, lang: str) -> str:
        is_id = lang.startswith("id")
        road = float(getattr(snap, "road_temp", 30.0) or 30.0)
        air = float(getattr(snap, "air_temp", 22.0) or 22.0)
        grip_code = int(getattr(snap, "track_grip_status", 2) or 2)
        rain = int(getattr(snap, "rain_intensity", 0) or 0)
        grip_en, grip_id = _GRIP_DESC.get(grip_code, ("optimum", "optimum"))
        if rain > 0:
            core = (
                f"mulai ada hujan intensitas ringan, suhu aspal {road:.0f}°C dan grip {grip_id}."
                if is_id else f"rain intensity picking up, track is {road:.0f}°C and {grip_en}."
            )
            tip = "Waspadai kerbs licin di pengereman." if is_id else "Be smooth over painted kerbs on exit."
        else:
            if style == "concise":
                return f"Trek kering {road:.0f}°C, grip {grip_id}." if is_id else f"Dry track {road:.0f}°C, {grip_en} grip."
            core = (
                f"cuaca cerah trek kering, suhu aspal {road:.0f}°C dengan kondisi {grip_id}."
                if is_id else f"track is dry at {road:.0f}°C, air {air:.0f}°C, surface grip is {grip_en}."
            )
            tip = "Belum ada tanda hujan." if is_id else "Zero rain radar nearby, conditions look stable."
        return self._compose(core, tip=tip, style=style, language=lang)

    def _format_session(self, snap: TelemetrySnapshot, style: str, lang: str) -> str:
        is_id = lang.startswith("id")
        secs = float(getattr(snap, "session_time_left_s", 0.0) or 0.0)
        mins = int(round(secs / 60.0))
        if secs <= 0.0 and snap.total_laps > 0:
            rem_laps = max(0, int(snap.total_laps) - int(snap.completed_laps))
            core = f"sisa {rem_laps} lap menuju finis." if is_id else f"{rem_laps} laps left to the checkered flag."
            tip = "Bensin aman." if is_id else "Keep it clean to the flag."
            return self._compose(core, tip=tip, style=style, language=lang)
        if style == "concise":
            return f"Sisa waktu {mins} menit." if is_id else f"{mins} minutes remaining."
        core = f"waktu sesi tersisa sekitar {mins} menit." if is_id else f"about {mins} minutes remaining in this session."
        tip = f"Perkiraan bensin tersisa {snap.laps_remaining:.1f} lap." if is_id else f"Fuel gives you around {snap.laps_remaining:.1f} laps."
        return self._compose(core, tip=tip, style=style, language=lang)

    def _format_box(self, snap: TelemetrySnapshot, style: str, lang: str) -> str:
        is_id = lang.startswith("id")
        pw = str(getattr(snap, "pit_window_status", "STANDBY") or "STANDBY").upper()
        laps = float(snap.laps_remaining)
        if pw == "OPEN":
            core = "box lap ini, kru siap melayani pitstop." if is_id else "box this lap, pit window is open and crew is ready."
            tip = "Aktifkan pit limiter tepat di garis masuk." if is_id else "Remember pit limiter before the white line."
        else:
            core = (
                f"tetap di trek, pit window masih {pw.lower()} dengan bensin {laps:.1f} lap."
                if is_id else f"stay out for now, pit window is {pw.lower()}, fuel good for {laps:.1f} laps."
            )
            tip = "Pertahankan pace sampai window terbuka." if is_id else "Stay clean until the window opens."
        return self._compose(core, tip=tip, style=style, language=lang)

    def route_and_evaluate(
        self,
        query: str,
        snap: TelemetrySnapshot,
        language: str = "en",
        style: str = "natural",
    ) -> Optional[RoutingResult]:
        """
        Attempts to match query locally in 0 ms before falling back to Groq LLM.
        Returns `RoutingResult` with natural display text + spoken TTS text, or `None`.
        """
        clean_q = str(query or "").strip().lower()
        if not clean_q:
            return None

        intent = self._classify_intent(clean_q)
        if intent is None:
            return None

        eff_style = resolve_effective_style(style, snap, is_llm=False)
        lang = str(language or "en").strip().lower()

        if intent == "fuel":
            text, rname = self._format_fuel(snap, eff_style, lang), "fuel_remaining"
        elif intent == "tyres":
            text, rname = self._format_tyres(snap, eff_style, lang), "tyre_pressures"
        elif intent == "health":
            text, rname = self._format_health(clean_q, snap, eff_style, lang)
        elif intent == "weather":
            text, rname = self._format_weather(snap, eff_style, lang), "weather_conditions"
        elif intent == "session":
            text, rname = self._format_session(snap, eff_style, lang), "session_time_left"
        elif intent == "laps":
            text, rname = self._format_laps(snap, eff_style, lang), "lap_times"
        elif intent == "position":
            text, rname = self._format_position(snap, eff_style, lang), "race_position"
        elif intent == "gap":
            text, rname = self._format_gap(clean_q, snap, eff_style, lang), "gap_interval"
        elif intent == "box":
            text, rname = self._format_box(snap, eff_style, lang), "box_strategy"
        else:
            return None

        spoken = normalize_for_speech(text, language=lang)
        return RoutingResult(
            is_local=True,
            response_text=text,
            route_name=rname,
            spoken_text=spoken,
            effective_style=eff_style,
        )


# ==============================================================================
# ROLLING DIALOGUE MEMORY (3-TURN SLIDING WINDOW)
# ==============================================================================

class RollingDialogueMemory:
    """
    Maintains a rolling short conversation window (default 3 turns) per stint
    so follow-up questions work naturally without context bloat.
    """
    def __init__(self, max_turns: int = 3, timeout_s: float = 120.0):
        self.max_turns = max(1, int(max_turns or 3))
        self.timeout_s = timeout_s
        self.turns: List[Dict[str, str]] = []
        self._last_active_time = time.time()

    def add_turn(self, driver_msg: str, engineer_msg: str):
        self.check_timeout()
        self.turns.append({"driver": driver_msg, "engineer": engineer_msg})
        while len(self.turns) > self.max_turns:
            self.turns.pop(0)
        self._last_active_time = time.time()

    def check_timeout(self):
        if (time.time() - self._last_active_time) > self.timeout_s:
            self.flush()

    def flush(self):
        self.turns.clear()
        self._last_active_time = time.time()

    def get_messages(self) -> List[Dict[str, str]]:
        self.check_timeout()
        msgs: List[Dict[str, str]] = []
        for turn in self.turns:
            msgs.append({"role": "user", "content": turn["driver"]})
            msgs.append({"role": "assistant", "content": turn["engineer"]})
        return msgs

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
# RACE ENGINEER REASONING ENGINE (GROQ HTTP KEEP-ALIVE + STREAMING LLM)
# ==============================================================================

_STYLE_TOKEN_BUDGETS: Dict[str, int] = {
    "concise": 30,
    "natural": 55,
    "detailed": 90,
}


class RaceEngineer:
    """
    Central race engineer intelligence coordinator:
    - Instant local Fast-Path routing with natural randomized phrasing
    - Style-aware Groq `llama-3.1-8b-instant` streaming over HTTP keep-alive
    - Spoken-number radio normalization ready for streaming Cloud or Local Kokoro TTS
    """

    def __init__(self, config: AppConfig, local_tts=None):
        self.config = config
        self._local_tts = local_tts
        self.router = HybridQueryRouter()
        turns_cap = max(1, min(6, int(getattr(config.ai, "history_max_turns", 3) or 3)))
        self.memory = RollingDialogueMemory(
            max_turns=turns_cap,
            timeout_s=config.ai.history_timeout_s,
        )
        self._http_client: Optional[httpx.Client] = None
        self._async_http_client: Optional[httpx.AsyncClient] = None
        self._groq_client = None
        self._async_groq_client = None
        self._init_clients()

    def _init_clients(self) -> None:
        self._groq_client = None
        self._async_groq_client = None
        api_key = getattr(self.config.ai, "groq_api_key", None)
        if not api_key:
            return
        try:
            from groq import AsyncGroq, Groq
            if self._http_client is None:
                self._http_client = httpx.Client(
                    timeout=httpx.Timeout(6.0, connect=3.0),
                    limits=httpx.Limits(max_keepalive_connections=4, max_connections=8),
                )
            try:
                self._groq_client = Groq(
                    api_key=api_key,
                    http_client=self._http_client,
                    timeout=6.0,
                    max_retries=0,
                )
            except TypeError:
                try:
                    self._groq_client = Groq(api_key=api_key, timeout=6.0, max_retries=0)
                except TypeError:
                    self._groq_client = Groq(api_key=api_key)

            try:
                if self._async_http_client is None:
                    self._async_http_client = httpx.AsyncClient(
                        timeout=httpx.Timeout(6.0, connect=3.0),
                        limits=httpx.Limits(max_keepalive_connections=4, max_connections=8),
                    )
                self._async_groq_client = AsyncGroq(
                    api_key=api_key,
                    http_client=self._async_http_client,
                    timeout=6.0,
                    max_retries=0,
                )
            except Exception:
                self._async_groq_client = None
        except Exception:
            self._groq_client = None
            self._async_groq_client = None

    def sync_config(self) -> None:
        self.memory.max_turns = max(1, min(6, int(getattr(self.config.ai, "history_max_turns", 3) or 3)))
        self.memory.timeout_s = float(getattr(self.config.ai, "history_timeout_s", 120) or 120)

    def update_api_key(self, new_key: Optional[str]) -> None:
        self.config.ai.groq_api_key = new_key
        self._init_clients()

    def resolve_engineer_name(self, override: Optional[str] = None) -> str:
        """Resolves dynamic engineer persona from the centralized VoiceProfile when not explicitly overridden."""
        if override and str(override).strip():
            return str(override).strip()
        return get_active_voice_profile(self.config, local_tts=self._local_tts).display_name

    def _build_system_prompt(
        self,
        snap: TelemetrySnapshot,
        language: str,
        engineer_name: Optional[str] = None,
        driver_name: str = "Driver",
        effective_style: str = "natural",
    ) -> str:
        eng_name = self.resolve_engineer_name(engineer_name)
        fl_p, fr_p, rl_p, rr_p = snap.tyres_psi
        fl_t, fr_t, rl_t, rr_t = snap.tyres_temp
        fl_b, fr_b, rl_b, rr_b = snap.brake_temps

        lang_instruction = (
            "Respond strictly in natural spoken Bahasa Indonesia radio phrasing."
            if str(language).lower().startswith("id")
            else "Respond strictly in natural spoken F1/GT3 British-style pit radio English."
        )

        if effective_style == "concise":
            style_instruction = "STYLE: ULTRA-CONCISE. Under 12 words, 1 punchy sentence, zero filler words."
        elif effective_style == "detailed":
            style_instruction = "STYLE: DETAILED STRATEGY. 2 to 3 concise spoken sentences giving tactical insight and actionable tip."
        else:
            style_instruction = "STYLE: NATURAL PIT WALL. Start naturally (e.g. 'Copy', 'Yeah', 'Understood') and deliver 1 to 2 short spoken sentences."

        return f"""You are {eng_name}, {driver_name}'s calm GT3/F1 race engineer speaking live on team radio.
Sound human, grounded, and calm like Peter Bonnington or Gianpiero Lambiase — never lecture, never recite raw 4-wheel tables unless a specific corner is out of window.
NEVER use markdown, asterisks, bullet points, hashtags, parentheses, or emojis (audio output only).
{style_instruction}
{lang_instruction}

LIVE CAR TELEMETRY:
- Car: {snap.car_model} at {snap.track} | Pos: P{snap.position} | Lap: {snap.completed_laps}/{snap.total_laps}
- Last/Best: {snap.last_lap_time} / {snap.best_lap_time} | Speed: {snap.speed_kmh:.0f} km/h
- Fuel: {snap.fuel_liters:.1f} L ({snap.laps_remaining:.1f} laps at {snap.fuel_per_lap:.2f} L/lap) | Pit Window: {snap.pit_window_status}
- Tyre PSI: FL {fl_p:.1f}, FR {fr_p:.1f}, RL {rl_p:.1f}, RR {rr_p:.1f} | Temps C: FL {fl_t:.0f}, FR {fr_t:.0f}, RL {rl_t:.0f}, RR {rr_t:.0f}
- Brakes C: FL {fl_b:.0f}, FR {fr_b:.0f}, RL {rl_b:.0f}, RR {rr_b:.0f} | Track/Air C: {getattr(snap, 'road_temp', 30):.0f}/{getattr(snap, 'air_temp', 22):.0f}
- Gaps: Ahead {snap.gap_ahead:.2f}s, Behind {snap.gap_behind:.2f}s | InPit: {snap.is_in_pit}
"""

    def _build_llm_messages(
        self,
        query: str,
        snap: TelemetrySnapshot,
        language: str,
        eng_name: str,
        drv_name: str,
        effective_style: str,
    ) -> List[dict]:
        sys_prompt = self._build_system_prompt(
            snap,
            language=language,
            engineer_name=eng_name,
            driver_name=drv_name,
            effective_style=effective_style,
        )
        msgs = [{"role": "system", "content": sys_prompt}]
        msgs.extend(self.memory.get_messages())
        msgs.append({"role": "user", "content": query})
        return msgs

    def _try_greeting_or_fast_path(
        self,
        query: str,
        snap: TelemetrySnapshot,
        language: str,
        eng_name: str,
        drv_name: str,
        style_pref: str,
        spotter_last_active_ts: float,
    ) -> Optional[Tuple[str, bool, dict]]:
        start_time = time.time()
        q_clean = re.sub(r"[^\w\s]", "", query.lower()).strip()
        eng_lower = eng_name.lower()
        name_call_patterns = (
            rf"^(?:hey|hi|hello|halo|yo|oi)?\s*{re.escape(eng_lower)}(?:\s+(?:are you there|you there|copy|radio check|cek|masuk))?$",
            rf"^{re.escape(eng_lower)}\s+(?:here|over)$",
        )
        if any(re.match(p, q_clean) for p in name_call_patterns):
            eff_style = resolve_effective_style(
                style_pref, snap, is_llm=False, spotter_last_active_ts=spotter_last_active_ts
            )
            if str(language).lower().startswith("id"):
                reply = f"Masuk {drv_name}, ini {eng_name} di pit wall. Silakan."
            else:
                reply = (
                    f"Loud and clear, {drv_name}."
                    if eff_style == "concise"
                    else f"Copy {drv_name}, {eng_name} here on the pit wall. Loud and clear, go ahead."
                )
            self.memory.add_turn(query, reply)
            return reply, True, {
                "route": "local_fast_path",
                "route_name": "engineer_roleplay_ack",
                "effective_style": eff_style,
                "spoken_text": normalize_for_speech(reply, language=language),
                "latency_ms": round((time.time() - start_time) * 1000.0, 1),
            }

        eff_style = resolve_effective_style(
            style_pref, snap, is_llm=False, spotter_last_active_ts=spotter_last_active_ts
        )
        local_result = self.router.route_and_evaluate(query, snap, language=language, style=eff_style)
        if local_result is not None:
            self.memory.add_turn(query, local_result.response_text)
            return local_result.response_text, True, {
                "route": "local_fast_path",
                "route_name": local_result.route_name,
                "effective_style": eff_style,
                "spoken_text": local_result.spoken_text or normalize_for_speech(local_result.response_text, language=language),
                "latency_ms": round((time.time() - start_time) * 1000.0, 1),
            }
        return None

    def process_query(
        self,
        query: str,
        snap: TelemetrySnapshot,
        engineer_name: Optional[str] = None,
        driver_name: str = "Driver",
        *,
        spotter_last_active_ts: float = 0.0,
    ) -> Tuple[str, bool, dict]:
        """
        Synchronous query processing: checks Fast-Path in 0ms, else runs streaming Groq
        `llama-3.1-8b-instant` (`stream=True`) over persistent HTTP keep-alive connection.
        """
        start_time = time.time()
        profile = get_active_voice_profile(self.config, local_tts=self._local_tts)
        language = profile.language
        eng_name = (engineer_name or profile.display_name).strip()
        drv_name = (driver_name or "Driver").strip()
        style_pref = getattr(self.config.ai, "engineer_style", "adaptive")

        local_hit = self._try_greeting_or_fast_path(
            query, snap, language, eng_name, drv_name, style_pref, spotter_last_active_ts
        )
        if local_hit is not None:
            return local_hit

        eff_style = resolve_effective_style(
            style_pref, snap, is_llm=True, spotter_last_active_ts=spotter_last_active_ts
        )
        max_tok = _STYLE_TOKEN_BUDGETS.get(eff_style, 55)

        if not self._groq_client:
            fallback = (
                f"Copy {drv_name}, telemetry is solid, keep pushing."
                if not str(language).lower().startswith("id")
                else f"Dimengerti {drv_name}, telemetri normal, terus memacu."
            )
            self.memory.add_turn(query, fallback)
            return fallback, False, {
                "route": "groq_offline_fallback",
                "effective_style": eff_style,
                "spoken_text": normalize_for_speech(fallback, language=language),
                "latency_ms": 0.0,
            }

        model_to_use = getattr(self.config.ai, "groq_llm_model", None) or "llama-3.1-8b-instant"
        messages = self._build_llm_messages(query, snap, language, eng_name, drv_name, eff_style)

        def _call_groq_model(model_id: str) -> str:
            # Prefer stream=True for minimal TTFT; handle MagicMock sync returns seamlessly
            try:
                resp = self._groq_client.chat.completions.create(
                    model=model_id,
                    messages=messages,
                    max_tokens=max_tok,
                    temperature=self.config.ai.temperature,
                    stream=True,
                )
            except TypeError:
                resp = self._groq_client.chat.completions.create(
                    model=model_id,
                    messages=messages,
                    max_tokens=max_tok,
                    temperature=self.config.ai.temperature,
                )

            if hasattr(resp, "choices"):
                raw = resp.choices[0].message.content
            else:
                chunks = []
                for ev in resp:
                    delta = getattr(ev.choices[0], "delta", None) if getattr(ev, "choices", None) else None
                    piece = getattr(delta, "content", None) if delta is not None else None
                    if piece:
                        chunks.append(piece)
                raw = "".join(chunks)
            return re.sub(r"[\*#_`]", "", str(raw or "")).strip()

        try:
            response_text = _call_groq_model(model_to_use)
            self.memory.add_turn(query, response_text)
            return response_text, False, {
                "route": f"groq_{model_to_use}",
                "effective_style": eff_style,
                "spoken_text": normalize_for_speech(response_text, language=language),
                "latency_ms": round((time.time() - start_time) * 1000.0, 1),
            }
        except Exception as e:
            if is_network_offline_error(e):
                return OFFLINE_RADIO_MESSAGE, False, {
                    "route": "groq_offline",
                    "offline": True,
                    "error": str(e),
                    "latency_ms": 0.0,
                }
            fallback_model = "llama-3.3-70b-versatile" if model_to_use != "llama-3.3-70b-versatile" else "llama-3.1-8b-instant"
            try:
                response_text = _call_groq_model(fallback_model)
                self.memory.add_turn(query, response_text)
                return response_text, False, {
                    "route": f"groq_fallback_{fallback_model}",
                    "effective_style": eff_style,
                    "spoken_text": normalize_for_speech(response_text, language=language),
                    "latency_ms": round((time.time() - start_time) * 1000.0, 1),
                }
            except Exception as e2:
                if is_network_offline_error(e2):
                    return OFFLINE_RADIO_MESSAGE, False, {
                        "route": "groq_offline",
                        "offline": True,
                        "error": str(e2),
                        "latency_ms": 0.0,
                    }
                err_msg = (
                    "Radio interference, repeat message."
                    if not str(language).lower().startswith("id")
                    else "Ada gangguan radio, tolong ulangi."
                )
                return err_msg, False, {"route": "groq_error", "error": str(e2), "latency_ms": 0.0}

    async def stream_query_sentences(
        self,
        query: str,
        snap: TelemetrySnapshot,
        engineer_name: Optional[str] = None,
        driver_name: str = "Driver",
        *,
        spotter_last_active_ts: float = 0.0,
    ) -> AsyncIterator[Tuple[str, bool, dict]]:
        """
        Async streaming generator yielding `(sentence_text, is_final, stats_meta)` so
        sentence 1 hits TTS synthesis & speaker output while Groq LLM streams sentence 2+.
        """
        start_time = time.time()
        profile = get_active_voice_profile(self.config, local_tts=self._local_tts)
        language = profile.language
        eng_name = (engineer_name or profile.display_name).strip()
        drv_name = (driver_name or "Driver").strip()
        style_pref = getattr(self.config.ai, "engineer_style", "adaptive")

        local_hit = self._try_greeting_or_fast_path(
            query, snap, language, eng_name, drv_name, style_pref, spotter_last_active_ts
        )
        if local_hit is not None:
            reply_text, _is_fast, stats = local_hit
            sents = split_speech_sentences(reply_text) or [reply_text]
            for idx, s in enumerate(sents):
                is_last = (idx == len(sents) - 1)
                meta = dict(stats)
                meta["is_fast"] = True
                meta["spoken_text"] = normalize_for_speech(s, language=language)
                meta["full_reply"] = reply_text
                yield s, is_last, meta
            return

        eff_style = resolve_effective_style(
            style_pref, snap, is_llm=True, spotter_last_active_ts=spotter_last_active_ts
        )
        max_tok = _STYLE_TOKEN_BUDGETS.get(eff_style, 55)
        model_to_use = getattr(self.config.ai, "groq_llm_model", None) or "llama-3.1-8b-instant"

        if self._async_groq_client is None:
            reply, is_fast, stats = await asyncio_to_thread_fallback(
                self.process_query,
                query,
                snap,
                engineer_name=eng_name,
                driver_name=drv_name,
                spotter_last_active_ts=spotter_last_active_ts,
            )
            sents = split_speech_sentences(reply) or [reply]
            for idx, s in enumerate(sents):
                is_last = (idx == len(sents) - 1)
                meta = dict(stats)
                meta["is_fast"] = is_fast
                meta["spoken_text"] = normalize_for_speech(s, language=language)
                meta["full_reply"] = reply
                yield s, is_last, meta
            return

        messages = self._build_llm_messages(query, snap, language, eng_name, drv_name, eff_style)
        buffer = ""
        all_parts: List[str] = []
        emitted_any = False

        try:
            stream = await self._async_groq_client.chat.completions.create(
                model=model_to_use,
                messages=messages,
                max_tokens=max_tok,
                temperature=self.config.ai.temperature,
                stream=True,
            )
            async for chunk in stream:
                delta = getattr(chunk.choices[0], "delta", None) if getattr(chunk, "choices", None) else None
                piece = getattr(delta, "content", None) if delta is not None else None
                if not piece:
                    continue
                piece_clean = re.sub(r"[\*#_`]", "", piece)
                buffer += piece_clean
                # Emit previous sentence only once the next sentence starts so the final
                # sentence stays buffered until EOF and carries `is_final=True`.
                while True:
                    m = re.search(r"^(.+?[.!?])\s+(.+)$", buffer, re.DOTALL)
                    if not m:
                        break
                    cand = m.group(1).strip()
                    rest = m.group(2).lstrip()
                    if len(cand.split()) < 2:
                        break
                    all_parts.append(cand)
                    emitted_any = True
                    yield cand, False, {
                        "is_fast": False,
                        "route": f"groq_{model_to_use}",
                        "effective_style": eff_style,
                        "spoken_text": normalize_for_speech(cand, language=language),
                        "latency_ms": round((time.time() - start_time) * 1000.0, 1),
                    }
                    buffer = rest

            tail = re.sub(r"[\*#_`]", "", buffer).strip()
            if tail:
                all_parts.append(tail)
                full_reply = " ".join(all_parts).strip()
                self.memory.add_turn(query, full_reply)
                yield tail, True, {
                    "is_fast": False,
                    "route": f"groq_{model_to_use}",
                    "effective_style": eff_style,
                    "spoken_text": normalize_for_speech(tail, language=language),
                    "full_reply": full_reply,
                    "latency_ms": round((time.time() - start_time) * 1000.0, 1),
                }
            elif emitted_any:
                full_reply = " ".join(all_parts).strip()
                self.memory.add_turn(query, full_reply)
                yield "", True, {
                    "is_fast": False,
                    "route": f"groq_{model_to_use}",
                    "effective_style": eff_style,
                    "spoken_text": "",
                    "full_reply": full_reply,
                    "latency_ms": round((time.time() - start_time) * 1000.0, 1),
                }
        except Exception as exc:
            if is_network_offline_error(exc):
                yield OFFLINE_RADIO_MESSAGE, True, {
                    "is_fast": False,
                    "route": "groq_offline",
                    "offline": True,
                    "error": str(exc),
                    "spoken_text": "",
                    "full_reply": OFFLINE_RADIO_MESSAGE,
                    "latency_ms": 0.0,
                }
            else:
                err_msg = (
                    "Radio interference, repeat message."
                    if not str(language).lower().startswith("id")
                    else "Ada gangguan radio, tolong ulangi."
                )
                yield err_msg, True, {
                    "is_fast": False,
                    "route": "groq_error",
                    "error": str(exc),
                    "spoken_text": err_msg,
                    "full_reply": err_msg,
                    "latency_ms": 0.0,
                }


async def asyncio_to_thread_fallback(fn, *args, **kwargs):
    import asyncio
    return await asyncio.to_thread(fn, *args, **kwargs)
