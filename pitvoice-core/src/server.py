"""
PitVoice Pro: Web Bridge Server & Real-Time Telemetry Streaming.
FastAPI and WebSocket bridge connecting ACC Shared Memory to the Web Dashboard.
"""

import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import threading
from typing import Dict, List, Optional, Set
import time

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# Resolve project directories
_SRC_DIR = Path(__file__).resolve().parent
_CORE_DIR = _SRC_DIR.parent
_PROJECT_ROOT = _CORE_DIR.parent

import sys
if str(_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(_CORE_DIR))

from pydantic import BaseModel

from src.config import load_config, save_config, AppConfig
from src.telemetry import (
    BaseTelemetryProvider,
    TelemetrySnapshot,
    create_telemetry_provider,
    MockTelemetryProvider,
    LiveSharedMemoryProvider
)
from src.engineer import RaceEngineer
from src.speech import EdgeTTSWrapper, GroqSTT
from src.proactive_watcher import RadioState, RadioCoordinator


class RadioQueryRequest(BaseModel):
    query: str
    language: str = "en"
    driver_name: str = "Driver"
    engineer_name: str = "Alex"
    voice: Optional[str] = None
    speaking_speed: float = 1.05
    generate_audio: bool = True


class RadioTTSRequest(BaseModel):
    text: str
    voice: str = "en-GB-RyanNeural"
    speaking_speed: float = 1.05


class RadioTranscribeRequest(BaseModel):
    audio_base64: str
    mime_type: str = "audio/webm"


class EngineStateRequest(BaseModel):
    is_running: bool
    ptt_binding: Optional[dict] = None
    driver_name: Optional[str] = None
    engineer_name: Optional[str] = None
    voice: Optional[str] = None
    speaking_speed: Optional[float] = None
    language: Optional[str] = None
    volume: Optional[float] = None


class GlobalPttListener:
    """
    Background global keyboard (Win32 GetAsyncKeyState / pynput) and steering wheel/gamepad (pygame)
    listener with native Python microphone capture (sounddevice) + TTS playback (pygame.mixer)
    so PTT works reliably even when Assetto Corsa Competizione is in focus.
    """
    def __init__(self, hub: "RadioHub"):
        self.hub = hub
        self.is_engine_running: bool = True  # Default to True so PTT is instantly ready on startup
        self.binding: dict = {"type": "keyboard", "code": "Space", "label": "Space"}
        self.profile: dict = {
            "driver_name": "Driver",
            "engineer_name": "Alex",
            "voice": "en-GB-RyanNeural",
            "speaking_speed": 1.05,
            "language": "en",
            "volume": 1.0,
        }
        self._running: bool = False
        self._pressed: bool = False
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._kb_listener = None
        self._joy_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._rec_stream = None
        self._rec_chunks: List = []
        self._rec_start_ts: float = 0.0
        self._handling_bg_ptt: bool = False

    def update_state(
        self,
        is_running: bool,
        ptt_binding: Optional[dict] = None,
        profile_updates: Optional[dict] = None,
    ):
        with self._lock:
            self.is_engine_running = bool(is_running)
            if ptt_binding and isinstance(ptt_binding, dict):
                self.binding = ptt_binding
            if profile_updates and isinstance(profile_updates, dict):
                for k, v in profile_updates.items():
                    if v is not None:
                        self.profile[k] = v
            if not self.is_engine_running and self._pressed:
                self._pressed = False
                self._emit("stop")

    def _is_pitvoice_foreground(self) -> bool:
        if os.name != "nt":
            return False
        try:
            import ctypes
            hwnd = ctypes.windll.user32.GetForegroundWindow()
            if not hwnd:
                return False
            pid = ctypes.c_ulong()
            ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            return pid.value == os.getpid()
        except Exception:
            return False

    def _start_backend_recording(self):
        try:
            import sounddevice as sd
            self._rec_chunks = []
            self._rec_start_ts = time.time()

            def _cb(indata, frames, time_info, status):
                self._rec_chunks.append(indata.copy())

            self._rec_stream = sd.InputStream(samplerate=16000, channels=1, dtype="float32", callback=_cb)
            self._rec_stream.start()
        except Exception:
            self._rec_stream = None

    def _stop_backend_recording(self):
        stream = self._rec_stream
        self._rec_stream = None
        duration_s = max(0.0, time.time() - self._rec_start_ts)
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
        if not self._rec_chunks:
            return None, duration_s
        try:
            import io
            import wave
            import numpy as np
            audio_np = np.concatenate(self._rec_chunks, axis=0).flatten()
            pcm16 = (np.clip(audio_np, -1.0, 1.0) * 32767.0).astype(np.int16)
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(pcm16.tobytes())
            buf.seek(0)
            return buf, duration_s
        except Exception:
            return None, duration_s

    def _play_radio_beep(self, freq: float = 880.0, duration_ms: int = 40):
        """Plays a brief radio tone chirp (880Hz on press, 660Hz on release) for physical audio feedback."""
        try:
            import numpy as np
            import pygame
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=44100, size=-16, channels=2)
            sr = 44100
            n_samples = max(64, int(sr * (duration_ms / 1000.0)))
            t = np.linspace(0, duration_ms / 1000.0, n_samples, False)
            tone = np.sin(2 * np.pi * freq * t) * 0.18
            fade = min(n_samples // 4, int(sr * 0.005))
            if fade > 0:
                tone[:fade] *= np.linspace(0, 1, fade)
                tone[-fade:] *= np.linspace(1, 0, fade)
            stereo = np.column_stack((tone, tone))
            snd = pygame.sndarray.make_sound((stereo * 32767).astype(np.int16))
            snd.set_volume(0.5)
            snd.play()
        except Exception:
            pass

    def _play_mp3_bytes_native(self, mp3_b64: str, volume: float = 1.0):
        try:
            import base64
            import io
            import pygame
            raw_b64 = mp3_b64.split(",", 1)[-1] if "," in mp3_b64 else mp3_b64
            mp3_bytes = base64.b64decode(raw_b64)
            if not pygame.mixer.get_init():
                pygame.mixer.init()
            pygame.mixer.music.set_volume(max(0.0, min(1.0, float(volume))))
            pygame.mixer.music.load(io.BytesIO(mp3_bytes))
            pygame.mixer.music.play()
        except Exception:
            pass

    async def _process_background_ptt(self, wav_io, duration_s: float):
        try:
            await self.hub.broadcast({"type": "ptt_state", "state": "PROCESSING"})
            if wav_io is None or duration_s < 0.35:
                await self.hub.broadcast({"type": "ptt_state", "state": "IDLE"})
                return

            text = await asyncio.to_thread(self.hub.stt.transcribe_audio_buffer, wav_io, duration_s)
            if not text or not text.strip():
                await self.hub.broadcast({"type": "ptt_state", "state": "IDLE"})
                return

            prof = dict(self.profile)
            res = await self.hub.process_query(
                query=text.strip(),
                language=str(prof.get("language") or "en"),
                driver_name=str(prof.get("driver_name") or "Driver"),
                engineer_name=str(prof.get("engineer_name") or "Alex"),
                voice=prof.get("voice"),
                speaking_speed=float(prof.get("speaking_speed") or 1.05),
                generate_audio=True,
            )
            reply_text = res.get("reply") or ""
            audio_b64 = res.get("audio_base64")
            if audio_b64:
                threading.Thread(
                    target=self._play_mp3_bytes_native,
                    args=(audio_b64, float(prof.get("volume") or 1.0)),
                    daemon=True,
                ).start()

            await self.hub.broadcast({
                "type": "engineer_reply",
                "user_text": text.strip(),
                "text": reply_text,
                "engineer_name": str(prof.get("engineer_name") or "Alex"),
                "driver_name": str(prof.get("driver_name") or "Driver"),
            })
        except Exception:
            pass
        finally:
            await self.hub.broadcast({"type": "ptt_state", "state": "IDLE"})

    def _emit(self, action: str):
        if not self._loop or self._loop.is_closed():
            return
        if action == "start":
            with self._lock:
                if self._handling_bg_ptt:
                    return  # already recording
                self._handling_bg_ptt = True
            self._play_radio_beep(880.0, 45)  # High chirp on PTT engage
            self._start_backend_recording()
            try:
                asyncio.run_coroutine_threadsafe(
                    self.hub.broadcast({"type": "ptt_state", "state": "DRIVER_SPEAKING"}),
                    self._loop,
                )
            except Exception:
                pass
        elif action == "stop":
            with self._lock:
                if not self._handling_bg_ptt:
                    return
                self._handling_bg_ptt = False
            self._play_radio_beep(660.0, 35)  # Lower chirp on PTT release
            wav_io, duration_s = self._stop_backend_recording()
            try:
                asyncio.run_coroutine_threadsafe(
                    self._process_background_ptt(wav_io, duration_s),
                    self._loop,
                )
            except Exception:
                pass
            except Exception:
                pass

    def _matches_pynput_key(self, key, code: str) -> bool:
        from pynput import keyboard
        special_map = {
            "Space": (keyboard.Key.space,),
            "ArrowDown": (keyboard.Key.down,),
            "ArrowUp": (keyboard.Key.up,),
            "ArrowLeft": (keyboard.Key.left,),
            "ArrowRight": (keyboard.Key.right,),
            "Enter": (keyboard.Key.enter,),
            "NumpadEnter": (keyboard.Key.enter,),
            "Tab": (keyboard.Key.tab,),
            "Backspace": (keyboard.Key.backspace,),
            "Escape": (keyboard.Key.esc,),
            "ShiftLeft": (keyboard.Key.shift, keyboard.Key.shift_l),
            "ShiftRight": (keyboard.Key.shift, keyboard.Key.shift_r),
            "ControlLeft": (keyboard.Key.ctrl, keyboard.Key.ctrl_l),
            "ControlRight": (keyboard.Key.ctrl, keyboard.Key.ctrl_r),
            "AltLeft": (keyboard.Key.alt, keyboard.Key.alt_l),
            "AltRight": (keyboard.Key.alt, keyboard.Key.alt_r),
        }
        if code in special_map:
            return key in special_map[code]
        if code.startswith("F") and code[1:].isdigit():
            fk = getattr(keyboard.Key, code.lower(), None)
            return fk is not None and key == fk
        if code.startswith("Key") and len(code) == 4:
            target_char = code[3].lower()
            try:
                if getattr(key, "char", None) and key.char.lower() == target_char:
                    return True
            except Exception:
                pass
            try:
                if getattr(key, "vk", None) == ord(target_char.upper()):
                    return True
            except Exception:
                pass
        if code.startswith("Digit") and len(code) == 6:
            target_digit = code[5]
            try:
                if getattr(key, "char", None) == target_digit:
                    return True
            except Exception:
                pass
            try:
                if getattr(key, "vk", None) == ord(target_digit):
                    return True
            except Exception:
                pass
        return False

    def _resolve_win32_vk(self, code: str) -> Optional[int]:
        vk_map = {
            "Space": 0x20,
            "Enter": 0x0D,
            "NumpadEnter": 0x0D,
            "Tab": 0x09,
            "Backspace": 0x08,
            "Escape": 0x1B,
            "ShiftLeft": 0xA0,
            "ShiftRight": 0xA1,
            "ControlLeft": 0xA2,
            "ControlRight": 0xA3,
            "AltLeft": 0xA4,
            "AltRight": 0xA5,
            "ArrowLeft": 0x25,
            "ArrowUp": 0x26,
            "ArrowRight": 0x27,
            "ArrowDown": 0x28,
            "CapsLock": 0x14,
            "Backquote": 0xC0,
            "Minus": 0xBD,
            "Equal": 0xBB,
            "BracketLeft": 0xDB,
            "BracketRight": 0xDD,
            "Backslash": 0xDC,
            "Semicolon": 0xBA,
            "Quote": 0xDE,
            "Comma": 0xBC,
            "Period": 0xBE,
            "Slash": 0xBF,
            "Mouse1": 0x01,
            "Mouse2": 0x02,
            "Mouse3": 0x04,
            "Mouse4": 0x05,
            "Mouse5": 0x06,
        }
        if code in vk_map:
            return vk_map[code]
        if code.startswith("F") and code[1:].isdigit():
            fnum = int(code[1:])
            if 1 <= fnum <= 24:
                return 0x6F + fnum
        if code.startswith("Key") and len(code) == 4:
            ch = code[3].upper()
            if "A" <= ch <= "Z":
                return ord(ch)
        if len(code) == 1 and code.isalpha():
            return ord(code.upper())
        if code.startswith("Digit") and len(code) == 6:
            dg = code[5]
            if "0" <= dg <= "9":
                return ord(dg)
        if len(code) == 1 and code.isdigit():
            return ord(code)
        if code.startswith("Numpad") and len(code) == 7 and code[6].isdigit():
            return 0x60 + int(code[6])
        return None

    def _win32_keyboard_loop(self):
        import ctypes
        user32 = ctypes.windll.user32
        while self._running:
            try:
                with self._lock:
                    active_kb = self.is_engine_running and self.binding.get("type") == "keyboard"
                    code = self.binding.get("code", "Space") if active_kb else ""

                if active_kb and code:
                    vk = self._resolve_win32_vk(code)
                    if vk is not None:
                        pressed_now = bool(user32.GetAsyncKeyState(vk) & 0x8000)
                        with self._lock:
                            if pressed_now and not self._pressed:
                                self._pressed = True
                                self._emit("start")
                            elif not pressed_now and self._pressed:
                                self._pressed = False
                                self._emit("stop")
            except Exception:
                pass
            time.sleep(1.0 / 60.0)

    def _start_keyboard(self):
        if os.name == "nt":
            self._kb_thread = threading.Thread(target=self._win32_keyboard_loop, daemon=True)
            self._kb_thread.start()
            return
        try:
            from pynput import keyboard

            def on_press(key):
                with self._lock:
                    if not self.is_engine_running or self.binding.get("type") != "keyboard":
                        return
                    code = self.binding.get("code", "Space")
                    if self._matches_pynput_key(key, code) and not self._pressed:
                        self._pressed = True
                        self._emit("start")

            def on_release(key):
                with self._lock:
                    if not self._pressed or self.binding.get("type") != "keyboard":
                        return
                    code = self.binding.get("code", "Space")
                    if self._matches_pynput_key(key, code):
                        self._pressed = False
                        self._emit("stop")

            self._kb_listener = keyboard.Listener(on_press=on_press, on_release=on_release)
            self._kb_listener.daemon = True
            self._kb_listener.start()
        except Exception:
            self._kb_listener = None

    def _joystick_loop(self):
        try:
            os.environ["SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS"] = "1"
            os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
            import pygame
            pygame.init()
            pygame.joystick.init()
            joysticks = []
            last_rescan = 0.0

            def _scan_joysticks():
                found = []
                for idx in range(pygame.joystick.get_count()):
                    try:
                        j = pygame.joystick.Joystick(idx)
                        j.init()
                        found.append(j)
                    except Exception:
                        pass
                return found

            from src.input_listener import XInputReader, is_xinput_button_pressed
            xinput = XInputReader()
            joysticks = _scan_joysticks()
            last_rescan = time.time()

            while self._running:
                try:
                    now = time.time()
                    if now - last_rescan > 2.0:
                        if pygame.joystick.get_count() != len(joysticks):
                            joysticks = _scan_joysticks()
                        last_rescan = now

                    pygame.event.pump()
                    with self._lock:
                        active_gamepad = self.is_engine_running and self.binding.get("type") == "gamepad"
                        btn_idx = int(self.binding.get("buttonIndex", -1)) if active_gamepad else -1

                    if active_gamepad and btn_idx >= 0:
                        pressed_now = False
                        for j in joysticks:
                            try:
                                if btn_idx < j.get_numbuttons() and j.get_button(btn_idx):
                                    pressed_now = True
                                    break
                            except Exception:
                                pass
                        if not pressed_now and xinput.available:
                            xi_mask = xinput.get_active_buttons_mask()
                            if xi_mask is not None and is_xinput_button_pressed(xi_mask, btn_idx):
                                pressed_now = True
                        with self._lock:
                            if pressed_now and not self._pressed:
                                self._pressed = True
                                self._emit("start")
                            elif not pressed_now and self._pressed:
                                self._pressed = False
                                self._emit("stop")
                except Exception:
                    pass
                time.sleep(1.0 / 60.0)
        except Exception:
            pass

    def start(self, loop: asyncio.AbstractEventLoop):
        if self._running:
            return
        self._running = True
        self._loop = loop
        self._start_keyboard()
        self._joy_thread = threading.Thread(target=self._joystick_loop, daemon=True)
        self._joy_thread.start()

    def stop(self):
        self._running = False
        if self._kb_listener:
            try:
                self._kb_listener.stop()
            except Exception:
                pass
            self._kb_listener = None


class RadioHub:
    """
    Manages push-to-talk states, driver queries, and AI race engineer voice synthesis.
    """
    def __init__(self, config: Optional[AppConfig] = None):
        self.config: AppConfig = config or load_config()
        self.engineer: RaceEngineer = RaceEngineer(self.config)
        self.tts: EdgeTTSWrapper = EdgeTTSWrapper()
        self.stt: GroqSTT = GroqSTT(self.config.ai)
        self.active_connections: Set[WebSocket] = set()
        self.current_state: str = "IDLE"

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.active_connections.add(ws)

    def disconnect(self, ws: WebSocket):
        self.active_connections.discard(ws)

    async def broadcast(self, message: dict):
        dead = set()
        for ws in list(self.active_connections):
            try:
                await ws.send_json(message)
            except Exception:
                dead.add(ws)
        for d in dead:
            self.active_connections.discard(d)

    async def handle_ptt(self, action: str):
        if action == "ptt_start":
            self.current_state = "DRIVER_SPEAKING"
            await self.broadcast({"type": "ptt_state", "state": "DRIVER_SPEAKING"})
        elif action == "ptt_stop":
            self.current_state = "PROCESSING"
            await self.broadcast({"type": "ptt_state", "state": "PROCESSING"})
            self.current_state = "IDLE"
            await self.broadcast({"type": "ptt_state", "state": "IDLE"})

    async def process_query(
        self,
        query: str,
        language: str = "en",
        driver_name: str = "Driver",
        engineer_name: str = "Alex",
        voice: Optional[str] = None,
        speaking_speed: float = 1.05,
        generate_audio: bool = True
    ) -> dict:
        snap = telemetry_hub.latest_snapshot
        if language:
            self.config.app.language = language
        reply_text, is_fast, stats = self.engineer.process_query(
            query,
            snap,
            engineer_name=engineer_name,
            driver_name=driver_name
        )
        
        audio_base64 = None
        if generate_audio and reply_text:
            try:
                if voice:
                    tts_voice = voice
                elif language == "id":
                    tts_voice = self.config.ai.tts_voice_id if (self.config.ai.tts_voice_id and "id-ID" in self.config.ai.tts_voice_id) else "id-ID-ArdiNeural"
                else:
                    tts_voice = self.config.ai.tts_voice_en or "en-GB-RyanNeural"

                # Convert float speed (e.g. 1.10 or 0.85) to Edge-TTS rate string ("+10%" or "-15%")
                speed_clamped = max(0.8, min(1.5, float(speaking_speed or 1.05)))
                pct = int(round((speed_clamped - 1.0) * 100))
                rate_str = f"+{pct}%" if pct >= 0 else f"{pct}%"

                mp3_bytes = await self.tts._stream_edge_tts_mp3(reply_text, tts_voice, rate=rate_str)
                if mp3_bytes:
                    import base64
                    audio_base64 = "data:audio/mp3;base64," + base64.b64encode(mp3_bytes).decode("utf-8")
            except Exception:
                audio_base64 = None

        return {
            "reply": reply_text,
            "is_fast": is_fast,
            "stats": stats,
            "audio_base64": audio_base64
        }


class TelemetryHub:
    """
    Coordinates reading telemetry from ACC Shared Memory (or Mock provider)
    and broadcasting updates to connected WebSockets.
    """
    def __init__(self, provider: Optional[BaseTelemetryProvider] = None, config: Optional[AppConfig] = None):
        self.config: AppConfig = config or load_config()
        self.provider: BaseTelemetryProvider = provider or create_telemetry_provider(self.config)
        self.active_connections: Set[WebSocket] = set()
        self.latest_snapshot: TelemetrySnapshot = self.provider.get_snapshot()
        self.is_running: bool = False
        self._task: Optional[asyncio.Task] = None
        self.poll_interval: float = 1.0 / max(1, self.config.telemetry.poll_rate_hz)

        # Rolling circuit trace buffer for the circuit telemetry view
        self.trace_history: List[dict] = []
        self._max_trace_points: int = 200

    def set_provider(self, provider: BaseTelemetryProvider):
        """Allows injecting a mock or live provider during runtime/testing."""
        self.provider = provider
        self.latest_snapshot = self.provider.get_snapshot()

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.add(websocket)
        # Immediately send the latest snapshot upon connection
        await websocket.send_json(self.serialize_snapshot(self.latest_snapshot))

    def disconnect(self, websocket: WebSocket):
        self.active_connections.discard(websocket)

    def serialize_snapshot(self, snap: TelemetrySnapshot) -> dict:
        data = {
            "speed_kmh": round(snap.speed_kmh, 1),
            "gear": snap.gear,
            "gear_str": snap.gear_str,
            "rpm": int(snap.rpm),
            "fuel_liters": round(snap.fuel_liters, 2),
            "fuel_per_lap": round(snap.fuel_per_lap, 2),
            "laps_remaining": round(snap.laps_remaining, 1),
            "tyres_psi": [round(p, 1) for p in snap.tyres_psi],
            "tyres_temp": [round(t, 1) for t in snap.tyres_temp],
            "brake_temps": [round(b, 1) for b in snap.brake_temps],
            "brake_input": round(snap.brake_input, 2),
            "lateral_g": round(snap.lateral_g, 2),
            "longitudinal_g": round(snap.longitudinal_g, 2),
            "flag": snap.flag,
            "completed_laps": snap.completed_laps,
            "total_laps": snap.total_laps,
            "position": snap.position,
            "last_lap_time": snap.last_lap_time,
            "best_lap_time": snap.best_lap_time,
            "car_model": snap.car_model,
            "track": snap.track,
            "is_live": snap.is_live,
            "is_in_pit": snap.is_in_pit,
            "pit_window_status": snap.pit_window_status,
            "gap_ahead": round(snap.gap_ahead, 2),
            "gap_behind": round(snap.gap_behind, 2),
            "road_temp": round(getattr(snap, "road_temp", 30.0), 1),
            "air_temp": round(getattr(snap, "air_temp", 24.0), 1),
            "normalized_car_position": getattr(snap, "normalized_car_position", 0.0),
            "timestamp": snap.timestamp,
            "circuit_trace": self.trace_history[-50:] if self.trace_history else []
        }
        return data

    async def broadcast_loop(self):
        """Asynchronous broadcast loop reading snapshots and notifying clients."""
        while self.is_running:
            try:
                snap = self.provider.get_snapshot()
                self.latest_snapshot = snap

                # Update circuit trace data point
                # If provider is mock or live, approximate throttle & brake
                throttle = 0.95 if snap.speed_kmh > 100 and snap.brake_input < 0.1 else 0.2
                self.trace_history.append({
                    "speed": round(snap.speed_kmh, 1),
                    "throttle": round(throttle * 100, 1),
                    "brake": round(snap.brake_input * 100, 1)
                })
                if len(self.trace_history) > self._max_trace_points:
                    self.trace_history.pop(0)

                if self.active_connections:
                    payload = self.serialize_snapshot(snap)
                    dead_sockets = set()
                    for ws in list(self.active_connections):
                        try:
                            await ws.send_json(payload)
                        except Exception:
                            dead_sockets.add(ws)
                    for dead in dead_sockets:
                        self.active_connections.discard(dead)

            except Exception as e:
                # Keep loop alive even on transient read errors
                pass

            await asyncio.sleep(self.poll_interval)

    def start(self):
        if not self.is_running:
            self.is_running = True
            loop = asyncio.get_event_loop()
            self._task = loop.create_task(self.broadcast_loop())

    def stop(self):
        self.is_running = False
        if self._task and not self._task.done():
            self._task.cancel()


# Global telemetry, radio, and background PTT hubs
telemetry_hub = TelemetryHub()
radio_hub = RadioHub()
global_ptt_listener = GlobalPttListener(radio_hub)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    telemetry_hub.start()
    global_ptt_listener.start(asyncio.get_running_loop())
    yield
    # Shutdown
    global_ptt_listener.stop()
    telemetry_hub.stop()


app = FastAPI(
    title="PitVoice Pro Web Bridge",
    description="Real-time telemetry and AI radio bridge for Assetto Corsa Competizione",
    version="1.0.0",
    lifespan=lifespan
)

# Enable CORS for local dev & dashboard access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static asset folders if they exist
assets_path = _PROJECT_ROOT / "assets"
if assets_path.exists():
    app.mount("/assets", StaticFiles(directory=str(assets_path)), name="assets")

audio_samples_path = _PROJECT_ROOT / "audio_samples"
if audio_samples_path.exists():
    app.mount("/audio_samples", StaticFiles(directory=str(audio_samples_path)), name="audio_samples")


@app.get("/")
async def get_index():
    preview_file = _PROJECT_ROOT / "preview.html"
    if preview_file.exists():
        return FileResponse(str(preview_file), media_type="text/html")
    return JSONResponse({"status": "ok", "message": "PitVoice Pro Server running. preview.html not found."})


@app.get("/api/status")
async def get_status():
    snap = telemetry_hub.latest_snapshot
    provider_name = "live" if snap.is_live else ("mock" if isinstance(telemetry_hub.provider, MockTelemetryProvider) else "standby")
    return {
        "status": provider_name,
        "is_live": snap.is_live,
        "provider": telemetry_hub.provider.__class__.__name__,
        "car_model": snap.car_model,
        "track": snap.track,
        "active_clients": len(telemetry_hub.active_connections),
        "timestamp": time.time()
    }


@app.get("/api/settings")
async def get_settings():
    cfg = telemetry_hub.config
    return {
        "name": cfg.app.name,
        "language": cfg.app.language,
        "tts_voice_en": cfg.ai.tts_voice_en,
        "tts_voice_id": cfg.ai.tts_voice_id,
        "groq_stt_model": cfg.ai.groq_stt_model,
        "groq_llm_model": cfg.ai.groq_llm_model,
        "groq_api_key": cfg.ai.groq_api_key or "",
        "poll_rate_hz": cfg.telemetry.poll_rate_hz,
        "mock_telemetry_enabled": cfg.telemetry.mock_telemetry_enabled,
        "keyboard_ptt_key": cfg.input.keyboard_ptt_key
    }


@app.post("/api/settings")
async def post_settings(payload: dict):
    cfg = telemetry_hub.config
    if "language" in payload:
        cfg.app.language = payload["language"]
    if "tts_voice_en" in payload:
        cfg.ai.tts_voice_en = payload["tts_voice_en"]
    if "tts_voice_id" in payload:
        cfg.ai.tts_voice_id = payload["tts_voice_id"]
    if "groq_api_key" in payload:
        cfg.ai.groq_api_key = payload["groq_api_key"]
    if "poll_rate_hz" in payload:
        cfg.telemetry.poll_rate_hz = int(payload["poll_rate_hz"])
    if "mock_telemetry_enabled" in payload:
        cfg.telemetry.mock_telemetry_enabled = bool(payload["mock_telemetry_enabled"])
    
    # Save back to config.yaml
    try:
        save_config(cfg)
    except Exception:
        pass

    return {
        "status": "ok",
        "settings": {
            "language": cfg.app.language,
            "tts_voice_en": cfg.ai.tts_voice_en,
            "tts_voice_id": cfg.ai.tts_voice_id,
            "mock_telemetry_enabled": cfg.telemetry.mock_telemetry_enabled
        }
    }


@app.websocket("/ws/telemetry")
async def websocket_telemetry(websocket: WebSocket):
    await telemetry_hub.connect(websocket)
    try:
        while True:
            # Keep socket alive and receive client messages/pings
            _ = await websocket.receive_text()
    except WebSocketDisconnect:
        telemetry_hub.disconnect(websocket)
    except Exception:
        telemetry_hub.disconnect(websocket)


@app.post("/api/engine/state")
async def post_engine_state(req: EngineStateRequest):
    global_ptt_listener.update_state(
        req.is_running,
        req.ptt_binding,
        profile_updates={
            "driver_name": req.driver_name,
            "engineer_name": req.engineer_name,
            "voice": req.voice,
            "speaking_speed": req.speaking_speed,
            "language": req.language,
            "volume": req.volume,
        },
    )
    return {
        "status": "ok",
        "is_running": global_ptt_listener.is_engine_running,
        "ptt_binding": global_ptt_listener.binding,
    }


@app.post("/api/radio/transcribe")
async def post_radio_transcribe(req: RadioTranscribeRequest):
    import base64
    raw_b64 = req.audio_base64.split(",", 1)[-1] if "," in req.audio_base64 else req.audio_base64
    try:
        audio_bytes = base64.b64decode(raw_b64)
    except Exception:
        return {"text": "", "error": "invalid_base64"}

    if len(audio_bytes) < 512 or not radio_hub.stt._client:
        return {"text": "", "error": "no_audio_or_stt_client"}

    mime = (req.mime_type or "audio/webm").split(";")[0].strip().lower()
    ext = "webm"
    if "ogg" in mime:
        ext = "ogg"
    elif "mp4" in mime or "m4a" in mime:
        ext = "mp4"
    elif "wav" in mime:
        ext = "wav"

    try:
        transcription = radio_hub.stt._client.audio.transcriptions.create(
            file=(f"ptt.{ext}", audio_bytes, mime),
            model=radio_hub.config.ai.groq_stt_model,
            prompt=radio_hub.stt.RACING_PROMPT,
            temperature=0.0,
            response_format="json",
        )
        text = transcription.text if hasattr(transcription, "text") else str(transcription)
        return {"text": text.strip()}
    except Exception as exc:
        return {"text": "", "error": str(exc)}


@app.post("/api/radio/tts")
async def post_radio_tts(req: RadioTTSRequest):
    if not req.text or not req.text.strip():
        return {"audio_base64": None}
    try:
        speed_clamped = max(0.8, min(1.5, float(req.speaking_speed or 1.05)))
        pct = int(round((speed_clamped - 1.0) * 100))
        rate_str = f"+{pct}%" if pct >= 0 else f"{pct}%"
        mp3_bytes = await radio_hub.tts._stream_edge_tts_mp3(
            req.text.strip(),
            req.voice or "en-GB-RyanNeural",
            rate=rate_str
        )
        if mp3_bytes:
            import base64
            return {"audio_base64": "data:audio/mp3;base64," + base64.b64encode(mp3_bytes).decode("utf-8")}
    except Exception:
        pass
    return {"audio_base64": None}


@app.post("/api/radio/query")
async def post_radio_query(req: RadioQueryRequest):
    res = await radio_hub.process_query(
        query=req.query,
        language=req.language,
        driver_name=req.driver_name,
        engineer_name=req.engineer_name,
        voice=req.voice,
        speaking_speed=req.speaking_speed,
        generate_audio=req.generate_audio
    )
    return res


@app.post("/api/desktop-shortcut")
async def create_desktop_shortcut():
    """Create a Windows Desktop shortcut (.lnk) for PitVoice Pro."""
    if os.name != "nt":
        return JSONResponse(status_code=400, content={"status": "error", "message": "Shortcut desktop hanya didukung di Windows."})

    import subprocess

    exe_candidate = _PROJECT_ROOT / "dist" / "PitVoice" / "PitVoice.exe"
    if getattr(sys, "frozen", False):
        target_path = sys.executable
        arguments = ""
        working_dir = str(Path(sys.executable).parent)
        icon_path = sys.executable
    elif exe_candidate.exists():
        target_path = str(exe_candidate)
        arguments = ""
        working_dir = str(exe_candidate.parent)
        icon_path = str(exe_candidate)
    else:
        py_exe = Path(sys.executable)
        pyw_exe = py_exe.with_name("pythonw.exe")
        target_path = str(pyw_exe if pyw_exe.exists() else py_exe)
        arguments = f'"{_PROJECT_ROOT / "run.py"}"'
        working_dir = str(_PROJECT_ROOT)
        ico = _PROJECT_ROOT / "assets" / "favicon.ico"
        icon_path = str(ico) if ico.exists() else target_path

    def _ps_esc(val: str) -> str:
        return val.replace("'", "''")

    ps_script = (
        "$desktop = [Environment]::GetFolderPath('Desktop'); "
        "$lnkPath = Join-Path $desktop 'PitVoice Pro.lnk'; "
        "$ws = New-Object -ComObject WScript.Shell; "
        "$sc = $ws.CreateShortcut($lnkPath); "
        f"$sc.TargetPath = '{_ps_esc(target_path)}'; "
        f"$sc.Arguments = '{_ps_esc(arguments)}'; "
        f"$sc.WorkingDirectory = '{_ps_esc(working_dir)}'; "
        f"$sc.IconLocation = '{_ps_esc(icon_path)},0'; "
        "$sc.Description = 'PitVoice Pro - AI Race Engineer'; "
        "$sc.Save(); "
        "Write-Output $lnkPath"
    )

    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        shortcut_path = proc.stdout.strip()
        return {"status": "ok", "shortcut_path": shortcut_path}
    except Exception as exc:
        return JSONResponse(status_code=500, content={"status": "error", "message": f"Gagal membuat shortcut: {exc}"})


# ============================================================================
# IN-GAME TRANSPARENT OVERLAY STATE & HUD PAGE
# ============================================================================
_overlay_state: dict = {
    "enabled": True,
    "is_running": False,
    "profile": "Race",
    "widgets": [
        {"type": "position", "x": 2, "y": 2, "w": 16, "h": 12, "opacity": 90},
        {"type": "dash", "x": 40, "y": 2, "w": 20, "h": 14, "opacity": 90},
        {"type": "radio", "x": 72, "y": 2, "w": 26, "h": 18, "opacity": 92},
        {"type": "tyres", "x": 2, "y": 74, "w": 18, "h": 24, "opacity": 90},
        {"type": "relative", "x": 75, "y": 72, "w": 23, "h": 26, "opacity": 90},
    ],
}
_overlay_controller_cb = None


def set_overlay_controller(cb):
    """Registers desktop overlay window show/hide callback from run.py."""
    global _overlay_controller_cb
    _overlay_controller_cb = cb


class OverlayConfigRequest(BaseModel):
    enabled: bool = True
    is_running: Optional[bool] = None
    profile: str = "Race"
    widgets: List[dict] = []


@app.get("/api/overlay/config")
async def get_overlay_config():
    return _overlay_state


@app.post("/api/overlay/config")
async def post_overlay_config(req: OverlayConfigRequest):
    _overlay_state["enabled"] = bool(req.enabled)
    if req.is_running is not None:
        _overlay_state["is_running"] = bool(req.is_running)
    _overlay_state["profile"] = req.profile or "Race"
    if req.widgets:
        _overlay_state["widgets"] = req.widgets

    should_show = bool(_overlay_state["enabled"])
    if _overlay_controller_cb is not None:
        try:
            _overlay_controller_cb(should_show)
        except Exception:
            pass
    return {"status": "ok", "showing": should_show, "overlay": _overlay_state}


@app.get("/overlay")
async def get_overlay_hud():
    from fastapi.responses import HTMLResponse
    html = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>PitVoice HUD Overlay</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    html, body {
      width: 100vw;
      height: 100vh;
      overflow: hidden;
      background: transparent !important;
      font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
      color: #F4F6F9;
      pointer-events: none;
      user-select: none;
      -webkit-app-region: no-drag;
    }
    #hud-root { position: relative; width: 100%; height: 100%; background: transparent !important; }
    .hud-card {
      position: absolute;
      background: rgba(13, 16, 23, 0.94);
      border: 1px solid rgba(255, 128, 0, 0.38);
      border-radius: 8px;
      padding: 8px 10px;
      display: flex;
      flex-direction: column;
      justify-content: center;
      font-variant-numeric: tabular-nums;
      overflow: hidden;
      box-shadow: 0 4px 16px rgba(0, 0, 0, 0.75);
    }
    .lbl { font-size: 10px; font-weight: 700; letter-spacing: 0.06em; color: #949BA8; text-transform: uppercase; }
    .val-orange { color: #FF8000; font-weight: 800; }
    .val-green { color: #00E676; font-weight: 800; }
    .val-amber { color: #FFB300; font-weight: 800; }
    .val-red { color: #FF424A; font-weight: 800; }
    .row { display: flex; justify-content: space-between; align-items: center; font-size: 12px; }
  </style>
</head>
<body>
  <div id="hud-root"></div>
  <script>
    let latestSnap = {};
    let latestRadio = { engineer: 'ALEX', text: 'Radio standby...' };
    let currentWidgets = [];

    const OVERLAY_TRACK_PATHS = {
      monza: "M 168.3,125.4 L 39.1,125.4 C 29.6,125.4 24.8,122.9 27.2,115.6 L 30.5,109.7 C 32.0,105.8 27.2,103.3 23.8,101.8 C 20.0,99.9 24.8,76.3 41.5,54.2 C 55.9,37.1 72.6,29.7 84.6,27.3 L 94.1,24.8 C 98.9,23.3 100.3,16.5 103.7,16.5 L 107.0,18.4 C 109.9,20.4 114.7,18.4 118.0,17.5 L 130.0,15.0 C 137.2,14.0 145.3,15.5 149.1,21.4 L 153.9,28.2 C 157.7,33.2 161.1,39.5 162.5,46.9 L 164.4,59.2 C 165.4,64.1 163.5,69.0 161.1,73.9 C 158.7,78.8 154.9,82.2 156.8,86.1 C 158.7,90.1 164.4,90.1 168.3,87.1 L 175.4,82.2 C 180.2,78.8 185.0,81.2 187.4,85.2 L 220.9,108.2 C 232.8,114.6 242.4,122.9 240.0,132.7 C 237.6,142.5 228.0,145.0 216.1,142.5 C 201.7,140.1 189.8,132.7 177.8,127.8 L 168.3,125.4 Z",
      spa: "M 70,135 L 45,110 C 35,95 45,75 68,68 L 120,30 C 140,18 165,24 185,42 L 222,72 C 235,85 230,105 210,115 L 165,132 C 145,140 120,125 105,135 Z",
      silverstone: "M 55,135 L 40,105 C 35,85 52,65 75,55 L 115,35 C 145,25 178,32 198,55 L 220,85 C 228,108 212,132 185,138 L 125,142 C 95,145 70,145 55,135 Z",
      nurburgring: "M 48,125 L 38,90 C 36,65 55,45 82,38 L 135,28 C 168,26 195,42 212,68 L 226,102 C 228,126 205,142 175,140 L 112,135 C 82,132 58,138 48,125 Z",
      imola: "M 42,118 L 62,82 C 78,62 110,48 145,44 L 195,38 C 218,38 230,55 224,78 L 205,112 C 192,132 158,138 122,134 L 72,130 C 50,130 35,128 42,118 Z",
      suzuka: "M 35,115 C 35,85 65,65 95,78 L 142,102 C 165,112 195,95 218,70 C 235,50 228,28 202,30 C 175,32 155,58 135,78 L 95,122 C 75,140 35,142 35,115 Z",
      default: "M 168.3,125.4 L 39.1,125.4 C 29.6,125.4 24.8,122.9 27.2,115.6 L 30.5,109.7 C 32.0,105.8 27.2,103.3 23.8,101.8 C 20.0,99.9 24.8,76.3 41.5,54.2 C 55.9,37.1 72.6,29.7 84.6,27.3 L 94.1,24.8 C 98.9,23.3 100.3,16.5 103.7,16.5 L 107.0,18.4 C 109.9,20.4 114.7,18.4 118.0,17.5 L 130.0,15.0 C 137.2,14.0 145.3,15.5 149.1,21.4 L 153.9,28.2 C 157.7,33.2 161.1,39.5 162.5,46.9 L 164.4,59.2 C 165.4,64.1 163.5,69.0 161.1,73.9 C 158.7,78.8 154.9,82.2 156.8,86.1 C 158.7,90.1 164.4,90.1 168.3,87.1 L 175.4,82.2 C 180.2,78.8 185.0,81.2 187.4,85.2 L 220.9,108.2 C 232.8,114.6 242.4,122.9 240.0,132.7 C 237.6,142.5 228.0,145.0 216.1,142.5 C 201.7,140.1 189.8,132.7 177.8,127.8 L 168.3,125.4 Z"
    };

    function getTrackSvgPath(trackName) {
      const t = (trackName || '').toLowerCase();
      for (const k of Object.keys(OVERLAY_TRACK_PATHS)) {
        if (k !== 'default' && t.includes(k)) return OVERLAY_TRACK_PATHS[k];
      }
      return OVERLAY_TRACK_PATHS.default;
    }

    function renderHud() {
      const root = document.getElementById('hud-root');
      if (!root) return;
      const d = latestSnap || {};
      const spd = Math.round(d.speed_kmh || 0);
      const gear = d.gear_str || 'N';
      const rpm = Math.round(d.rpm || 0);
      const rpmPct = Math.min(100, Math.round((rpm / 8500) * 100));
      const pos = d.position > 0 ? 'P' + d.position : 'P--';
      const fuel = (d.fuel_liters || 0).toFixed(1);
      const fpl = (d.fuel_per_lap || 0).toFixed(2);
      const lapsRem = (d.laps_remaining || 0).toFixed(1);
      const psi = Array.isArray(d.tyres_psi) ? d.tyres_psi : [0,0,0,0];
      const temps = Array.isArray(d.tyres_temp) ? d.tyres_temp : [0,0,0,0];
      const gapA = (d.gap_ahead || 0).toFixed(2);
      const gapB = (d.gap_behind || 0).toFixed(2);
      const psiCls = (v) => (v >= 26.8 && v <= 27.3) ? 'val-green' : (v > 0 ? 'val-amber' : '');

      root.innerHTML = currentWidgets.map(w => {
        const op = ((w.opacity || 90) / 100).toFixed(2);
        let body = '';
        switch (w.type) {
          case 'position':
            body = `<div class="lbl">POS • LAP ${d.completed_laps||0}/${d.total_laps||0}</div><div style="font-size:22px" class="val-orange">${pos} <span style="font-size:12px" class="val-green">${d.best_lap_time||'--:--.---'}</span></div>`;
            break;
          case 'relative':
            body = `<div class="lbl val-orange" style="margin-bottom:4px">RELATIVE</div><div class="row"><span>Ahead</span><span class="val-green">-${gapA}s</span></div><div class="row val-orange"><span>You (${pos})</span><span>${d.last_lap_time||'--:--.---'}</span></div><div class="row"><span>Behind</span><span>+${gapB}s</span></div>`;
            break;
          case 'dash':
            body = `<div class="row"><span class="lbl">GEAR <b style="color:#00E676">${gear}</b></span><span class="lbl">${rpm} RPM</span></div><div style="font-size:24px;font-weight:800;line-height:1.1">${spd} <span style="font-size:11px" class="val-orange">KM/H</span></div><div style="height:4px;background:#1C2029;border-radius:2px;margin-top:4px;overflow:hidden"><div style="width:${rpmPct}%;height:100%;background:#FF8000"></div></div>`;
            break;
          case 'delta':
            body = `<div class="lbl">BEST / LAST LAP</div><div style="font-size:15px" class="val-green">${d.best_lap_time || '--:--.---'}</div><div style="font-size:11px;color:#949BA8">Last: ${d.last_lap_time || '--:--.---'}</div>`;
            break;
          case 'tyres':
            body = `<div class="lbl val-orange" style="margin-bottom:4px">TYRES PSI / TEMP</div><div style="display:grid;grid-template-columns:1fr 1fr;gap:4px;font-size:11px"><span>FL <b class="${psiCls(psi[0])}">${Number(psi[0]||0).toFixed(1)}</b> <small style="color:#949BA8">${Math.round(temps[0]||0)}°</small></span><span>FR <b class="${psiCls(psi[1])}">${Number(psi[1]||0).toFixed(1)}</b> <small style="color:#949BA8">${Math.round(temps[1]||0)}°</small></span><span>RL <b class="${psiCls(psi[2])}">${Number(psi[2]||0).toFixed(1)}</b> <small style="color:#949BA8">${Math.round(temps[2]||0)}°</small></span><span>RR <b class="${psiCls(psi[3])}">${Number(psi[3]||0).toFixed(1)}</b> <small style="color:#949BA8">${Math.round(temps[3]||0)}°</small></span></div>`;
            break;
          case 'map': {
            const pathD = getTrackSvgPath(d.track);
            const norm = Math.max(0, Math.min(1, typeof d.normalized_car_position === 'number' ? d.normalized_car_position : 0));
            body = `<div class="row" style="margin-bottom:2px"><span class="lbl val-orange">TRACK MAP</span><span class="lbl">${(d.track||'ACC').toUpperCase()}</span></div><svg viewBox="0 0 260 165" style="width:100%;height:78%"><path id="ov-map-path" d="${pathD}" fill="none" stroke="#2E3440" stroke-width="8" stroke-linecap="round" stroke-linejoin="round"/><path d="${pathD}" fill="none" stroke="#FF8000" stroke-width="2.5" stroke-opacity="0.7" stroke-linecap="round" stroke-linejoin="round"/><circle id="ov-map-dot" cx="55" cy="130" r="6" fill="#00E676" stroke="#0B0D10" stroke-width="2" data-norm="${norm}"/></svg>`;
            break;
          }
          case 'fuel':
            body = `<div class="lbl">FUEL • ${lapsRem} LAPS LEFT</div><div style="font-size:18px;font-weight:800">${fuel}L <span style="font-size:11px" class="val-orange">${fpl}L/lap</span></div>`;
            break;
          case 'radar': {
            const latG = (d.lateral_g || 0).toFixed(2);
            body = `<div class="lbl val-orange" style="margin-bottom:4px">RADAR • ${latG}G</div><div style="display:flex;align-items:center;justify-content:center;height:65%"><div style="width:26px;height:44px;border:2px solid #FF8000;border-radius:4px;background:rgba(255,128,0,0.2)"></div></div>`;
            break;
          }
          case 'radio':
            body = `<div class="lbl val-orange">RADIO (${latestRadio.engineer})</div><div style="font-size:12px;margin-top:3px;line-height:1.3">"${latestRadio.text}"</div>`;
            break;
          case 'flag': {
            const flg = d.flag === 2 ? 'YELLOW' : (d.flag === 1 ? 'BLUE' : (d.flag === 4 ? 'CHECKERED' : 'GREEN'));
            const flgCls = d.flag === 2 ? 'val-amber' : (d.flag === 1 ? 'val-orange' : 'val-green');
            body = `<div class="lbl">TRACK FLAG</div><div style="font-size:15px" class="${flgCls}">${flg}</div>`;
            break;
          }
          case 'compact':
            body = `<div class="row"><span class="val-orange">${pos}</span><span><b>${spd}</b> km/h (${gear})</span><span class="val-green">${fuel}L</span><span style="color:#949BA8">${d.best_lap_time||'--:--'}</span></div>`;
            break;
          case 'pedals': {
            const brk = Math.round((d.brake_input || 0) * 100);
            const thr = Math.round(((d.throttle_input !== undefined && d.throttle_input !== null) ? d.throttle_input : (d.speed_kmh > 5 && brk < 10 ? 0.85 : 0)) * 100);
            body = `<div class="lbl" style="margin-bottom:4px">PEDALS • THR ${thr}% • BRK ${brk}%</div><div style="height:7px;background:#1C2029;border-radius:4px;overflow:hidden;margin-bottom:4px"><div style="width:${thr}%;height:100%;background:#00E676;transition:width 0.05s ease"></div></div><div style="height:7px;background:#1C2029;border-radius:4px;overflow:hidden"><div style="width:${brk}%;height:100%;background:#FF424A;transition:width 0.05s ease"></div></div>`;
            break;
          }
          default:
            body = `<div class="lbl val-orange">${(w.type||'HUD').toUpperCase()}</div><div style="font-size:12px">${d.car_model||'ACC'}</div>`;
        }
        return `<div class="hud-card" style="left:${w.x}%;top:${w.y}%;width:${w.w}%;height:${w.h}%;opacity:${op}">${body}</div>`;
      }).join('');

      const mapPath = document.getElementById('ov-map-path');
      const mapDot = document.getElementById('ov-map-dot');
      if (mapPath && mapDot && typeof mapPath.getTotalLength === 'function') {
        const norm = parseFloat(mapDot.getAttribute('data-norm') || '0') || 0;
        const pt = mapPath.getPointAtLength(norm * mapPath.getTotalLength());
        mapDot.setAttribute('cx', pt.x.toFixed(1));
        mapDot.setAttribute('cy', pt.y.toFixed(1));
      }
    }

    async function pollConfig() {
      try {
        const res = await fetch('/api/overlay/config');
        if (res.ok) {
          const cfg = await res.json();
          currentWidgets = Array.isArray(cfg.widgets) ? cfg.widgets : [];
          renderHud();
        }
      } catch(e) {}
    }

    function connectSockets() {
      const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
      const tWs = new WebSocket(`${proto}//${location.host}/ws/telemetry`);
      tWs.onmessage = (e) => { try { latestSnap = JSON.parse(e.data); renderHud(); } catch(err) {} };
      tWs.onclose = () => setTimeout(connectSockets, 2500);

      const rWs = new WebSocket(`${proto}//${location.host}/ws/radio`);
      rWs.onmessage = (e) => {
        try {
          const msg = JSON.parse(e.data);
          if (msg.type === 'engineer_reply' && msg.text) {
            latestRadio = { engineer: (msg.engineer_name || 'ALEX').toUpperCase(), text: msg.text };
            renderHud();
          }
        } catch(err) {}
      };
    }

    pollConfig();
    setInterval(pollConfig, 1500);
    connectSockets();
  </script>
</body>
</html>"""
    return HTMLResponse(html)


@app.websocket("/ws/radio")
async def websocket_radio(websocket: WebSocket):
    await radio_hub.connect(websocket)
    try:
        while True:
            raw = await websocket.receive_text()
            try:
                msg = json.loads(raw)
                action = msg.get("type")
                if action in ["ptt_start", "ptt_stop"]:
                    await radio_hub.handle_ptt(action)
                elif action == "query":
                    query_text = msg.get("query", "")
                    lang = msg.get("language", "en")
                    driver = msg.get("driver_name", "Driver")
                    res = await radio_hub.process_query(query_text, language=lang, driver_name=driver)
                    await websocket.send_json({
                        "type": "engineer_reply",
                        "query": query_text,
                        "reply": res["reply"],
                        "audio_base64": res.get("audio_base64"),
                        "is_fast": res.get("is_fast", True)
                    })
            except Exception:
                pass
    except WebSocketDisconnect:
        radio_hub.disconnect(websocket)
    except Exception:
        radio_hub.disconnect(websocket)
