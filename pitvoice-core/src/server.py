"""
PitVoice Pro: Web Bridge Server & Real-Time Telemetry Streaming.
FastAPI and WebSocket bridge connecting ACC Shared Memory to the Web Dashboard.
"""

import asyncio
from contextlib import asynccontextmanager
import json
import math
import os
from pathlib import Path
import threading
from typing import Dict, List, Optional, Set, Tuple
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
        self._kb_thread: Optional[threading.Thread] = None
        self._joy_thread: Optional[threading.Thread] = None
        self._lock = threading.RLock()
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
        from src.input_listener import Win32RawInputPoller

        user32 = ctypes.windll.user32
        raw_poller = Win32RawInputPoller()
        raw_poller.start()
        try:
            while self._running:
                try:
                    raw_poller.pump()
                    with self._lock:
                        active_kb = self.is_engine_running and self.binding.get("type") == "keyboard"
                        code = self.binding.get("code", "Space") if active_kb else ""

                    if active_kb and code:
                        vk = self._resolve_win32_vk(code)
                        if vk is not None:
                            pressed_now = raw_poller.is_key_down(vk) or bool(user32.GetAsyncKeyState(vk) & 0x8000)
                            action = None
                            with self._lock:
                                if pressed_now and not self._pressed:
                                    self._pressed = True
                                    action = "start"
                                elif not pressed_now and self._pressed:
                                    self._pressed = False
                                    action = "stop"
                            if action:
                                self._emit(action)
                except Exception:
                    pass
                time.sleep(1.0 / 60.0)
        finally:
            raw_poller.close()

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
            from src.input_listener import (
                XInputReader,
                _configure_sdl_directinput_env,
                _pygame_lock,
                is_xinput_button_pressed,
            )

            _configure_sdl_directinput_env()
            import pygame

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

            with _pygame_lock:
                if pygame.get_init():
                    try:
                        pygame.joystick.quit()
                    except Exception:
                        pass
                    if not pygame.mixer.get_init():
                        try:
                            pygame.quit()
                        except Exception:
                            pass
                        pygame.init()
                else:
                    pygame.init()
                pygame.joystick.init()
                joysticks = _scan_joysticks()

            xinput = XInputReader()
            last_rescan = time.time()

            while self._running:
                try:
                    now = time.time()
                    with _pygame_lock:
                        if not self._running or not pygame.get_init() or not pygame.joystick.get_init():
                            break
                        if now - last_rescan > 2.0:
                            if pygame.joystick.get_count() != len(joysticks):
                                joysticks = _scan_joysticks()
                            last_rescan = now

                        pygame.event.pump()
                        with self._lock:
                            active_gamepad = self.is_engine_running and self.binding.get("type") == "gamepad"
                            btn_idx = int(self.binding.get("buttonIndex", -1)) if active_gamepad else -1

                        pressed_now = False
                        if active_gamepad and btn_idx >= 0:
                            for j in joysticks:
                                try:
                                    if btn_idx < j.get_numbuttons() and j.get_button(btn_idx):
                                        pressed_now = True
                                        break
                                except Exception:
                                    pass

                    if active_gamepad and btn_idx >= 0:
                        if not pressed_now and xinput.available:
                            xi_mask = xinput.get_active_buttons_mask()
                            if xi_mask is not None and is_xinput_button_pressed(
                                xi_mask, btn_idx, include_sdl2_aliases=True
                            ):
                                pressed_now = True
                        action = None
                        with self._lock:
                            if pressed_now and not self._pressed:
                                self._pressed = True
                                action = "start"
                            elif not pressed_now and self._pressed:
                                self._pressed = False
                                action = "stop"
                        if action:
                            self._emit(action)
                except Exception:
                    pass
                time.sleep(1.0 / 60.0)
        except Exception:
            pass

    def start(self, loop: asyncio.AbstractEventLoop):
        if self._running:
            return
        from src.input_listener import check_uipi_privilege
        check_uipi_privilege()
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
        for t_attr in ("_kb_thread", "_joy_thread"):
            t = getattr(self, t_attr, None)
            setattr(self, t_attr, None)
            if t is not None and t.is_alive() and t is not threading.current_thread():
                t.join(timeout=0.5)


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


def get_tracks_dir() -> Path:
    """Returns persistent directory for learned 2D circuit JSON files."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / "tracks"
    return _PROJECT_ROOT / "tracks"


class TrackSplineRecorder:
    """
    Self-learning 2D track outline recorder using player (X, Z) world coordinates.
    Loads pre-existing tracks/{track_id}.json immediately when present, or samples a
    progressive live trail every 4.0m and saves a smoothed closed loop on valid lap completion.
    """

    def __init__(
        self,
        tracks_dir: Optional[Path] = None,
        sample_distance_m: float = 4.0,
        lap_close_tolerance_m: float = 25.0,
    ):
        self.tracks_dir: Path = tracks_dir or get_tracks_dir()
        try:
            self.tracks_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        self.sample_distance_m: float = float(sample_distance_m)
        self.lap_close_tolerance_m: float = float(lap_close_tolerance_m)
        self._saved_outlines: Dict[str, List[List[float]]] = {}
        self._current_track_id: str = ""
        self._recording_points: List[List[float]] = []
        self._last_sample_pos: Optional[Tuple[float, float]] = None
        self._last_completed_laps: Optional[int] = None
        self._lock = threading.Lock()

    @staticmethod
    def _smooth_closed_loop(points: List[List[float]]) -> List[List[float]]:
        """Applies light cyclic smoothing to a closed loop and pins Start/Finish closure."""
        if len(points) < 3:
            return list(points)
        open_pts = [list(p) for p in points]
        if len(open_pts) > 3 and math.hypot(open_pts[-1][0] - open_pts[0][0], open_pts[-1][1] - open_pts[0][1]) <= 1.0:
            open_pts.pop()

        n = len(open_pts)
        if n >= 6:
            smoothed: List[List[float]] = [list(open_pts[0])]
            for i in range(1, n):
                prev_pt = open_pts[i - 1]
                curr_pt = open_pts[i]
                next_pt = open_pts[(i + 1) % n]
                sx = round(0.2 * prev_pt[0] + 0.6 * curr_pt[0] + 0.2 * next_pt[0], 2)
                sz = round(0.2 * prev_pt[1] + 0.6 * curr_pt[1] + 0.2 * next_pt[1], 2)
                smoothed.append([sx, sz])
            open_pts = smoothed

        open_pts.append(list(open_pts[0]))
        return open_pts

    @staticmethod
    def sanitize_track_id(track_id: str) -> str:
        raw = (track_id or "").strip().lower()
        cleaned = "".join(c if (c.isalnum() or c in ("-", "_")) else "_" for c in raw).strip("_")
        return cleaned

    def _track_file(self, safe_id: str) -> Path:
        return self.tracks_dir / f"{safe_id}.json"

    def get_saved_outline(self, track_id: str) -> List[List[float]]:
        safe_id = self.sanitize_track_id(track_id)
        if not safe_id or safe_id in ("not_connected", "acc_menu", "acc"):
            return []
        with self._lock:
            if safe_id in self._saved_outlines:
                return self._saved_outlines[safe_id]

        path = self._track_file(safe_id)
        if path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                pts = raw.get("points", []) if isinstance(raw, dict) else raw
                if isinstance(pts, list) and pts:
                    norm_pts = [[float(p[0]), float(p[1])] for p in pts if isinstance(p, (list, tuple)) and len(p) >= 2]
                    with self._lock:
                        self._saved_outlines[safe_id] = norm_pts
                    return norm_pts
            except Exception:
                pass
        return []

    def _save_outline(self, safe_id: str, points: List[List[float]]) -> None:
        self.tracks_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "track_id": safe_id,
            "point_count": len(points),
            "points": points,
        }
        self._track_file(safe_id).write_text(json.dumps(payload), encoding="utf-8")
        with self._lock:
            self._saved_outlines[safe_id] = points

    def reset_recording(self) -> None:
        with self._lock:
            self._current_track_id = ""
            self._recording_points = []
            self._last_sample_pos = None
            self._last_completed_laps = None

    def update(self, snap: TelemetrySnapshot) -> None:
        raw_id = getattr(snap, "track_id", "") or snap.track
        safe_id = self.sanitize_track_id(raw_id)
        if not snap.is_live or not safe_id or safe_id in ("not_connected", "acc_menu", "acc"):
            return

        # Instant cache hit: if tracks/{track_id}.json exists, no recording is needed
        if self.get_saved_outline(safe_id):
            with self._lock:
                if safe_id != self._current_track_id:
                    self._current_track_id = safe_id
                    self._recording_points = []
                    self._last_sample_pos = None
                self._last_completed_laps = snap.completed_laps
            return

        player_car = next((c for c in getattr(snap, "cars", []) if c.get("is_player")), None)
        if player_car is None:
            return
        px = float(player_car.get("x", 0.0))
        pz = float(player_car.get("z", 0.0))

        points_to_save: Optional[List[List[float]]] = None
        with self._lock:
            if safe_id != self._current_track_id:
                self._current_track_id = safe_id
                self._recording_points = []
                self._last_sample_pos = None
                self._last_completed_laps = None

            if self._last_sample_pos is None:
                self._recording_points.append([round(px, 2), round(pz, 2)])
                self._last_sample_pos = (px, pz)
            else:
                dist = math.hypot(px - self._last_sample_pos[0], pz - self._last_sample_pos[1])
                if dist >= self.sample_distance_m and len(self._recording_points) < 6000:
                    self._recording_points.append([round(px, 2), round(pz, 2)])
                    self._last_sample_pos = (px, pz)

            if self._last_completed_laps is not None and snap.completed_laps > self._last_completed_laps:
                already_saved = safe_id in self._saved_outlines or self._track_file(safe_id).exists()
                if not already_saved and len(self._recording_points) >= 3:
                    first_pt = self._recording_points[0]
                    last_pt = self._recording_points[-1]
                    close_dist = min(
                        math.hypot(px - first_pt[0], pz - first_pt[1]),
                        math.hypot(last_pt[0] - first_pt[0], last_pt[1] - first_pt[1]),
                    )
                    if close_dist <= self.lap_close_tolerance_m:
                        raw_loop = list(self._recording_points)
                        if (
                            math.hypot(px - last_pt[0], pz - last_pt[1]) > 2.0
                            and math.hypot(px - first_pt[0], pz - first_pt[1]) > 2.0
                        ):
                            raw_loop.append([round(px, 2), round(pz, 2)])
                        points_to_save = self._smooth_closed_loop(raw_loop)
                        self._recording_points = []
                        self._last_sample_pos = None
                    else:
                        # Outlap/pit-exit lap did not close within 25m; restart loop at S/F
                        self._recording_points = [[round(px, 2), round(pz, 2)]]
                        self._last_sample_pos = (px, pz)
                else:
                    self._recording_points = []
                    self._last_sample_pos = None

            self._last_completed_laps = snap.completed_laps

        if points_to_save is not None:
            try:
                self._save_outline(safe_id, points_to_save)
            except Exception:
                pass

    def get_outline_payload(self, track_id: str) -> dict:
        safe_id = self.sanitize_track_id(track_id)
        saved = self.get_saved_outline(safe_id)
        with self._lock:
            live = list(self._recording_points) if safe_id and safe_id == self._current_track_id else []
        is_mapped = bool(saved)
        return {
            "track_outline": saved if is_mapped else live,
            "track_outline_live": live,
            "track_outline_saved": is_mapped,
            "is_track_mapped": is_mapped,
        }


class SplineLeaderboardTracker:
    """
    Projects active cars onto a recorded track spline (`tracks/{track_id}.json`),
    tracks per-car `completed_laps` across Start/Finish wraps (`>0.90 -> <0.10`),
    and ranks cars in descending order of `(completed_laps + spline_progress)`.
    Preserves official UDP `position` and `race_number` when available.
    """

    def __init__(self) -> None:
        self._session_track_id: str = ""
        self._last_progress: Dict[int, float] = {}
        self.completed_laps: Dict[int, int] = {}
        self._prev_pos: Dict[int, Tuple[float, float, float]] = {}
        self._cached_outline_id: Optional[int] = None
        self._cached_cum_len: List[float] = []
        self._cached_total_len: float = 0.0
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self._session_track_id = ""
            self._last_progress.clear()
            self.completed_laps.clear()
            self._prev_pos.clear()
            self._cached_outline_id = None
            self._cached_cum_len = []
            self._cached_total_len = 0.0

    def _prepare_polyline(self, points: List[List[float]]) -> Tuple[List[float], float]:
        if len(points) < 2:
            return [], 0.0
        pts_id = id(points)
        if pts_id == self._cached_outline_id and self._cached_total_len > 0.0:
            return self._cached_cum_len, self._cached_total_len
        cum_len = [0.0]
        total = 0.0
        for i in range(1, len(points)):
            seg = math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1])
            total += seg
            cum_len.append(total)
        closing = math.hypot(points[0][0] - points[-1][0], points[0][1] - points[-1][1])
        if closing > 5.0:
            total += closing
        self._cached_outline_id = pts_id
        self._cached_cum_len = cum_len
        self._cached_total_len = total
        return cum_len, total

    def project_point_with_distance(self, x: float, z: float, points: List[List[float]]) -> Tuple[float, float]:
        """Returns `(spline_progress, lateral_distance_m)` for world `(x, z)`."""
        cum_len, total_len = self._prepare_polyline(points)
        if total_len <= 1e-6 or len(points) < 2:
            return 0.0, float("inf")

        best_dist_sq = float("inf")
        best_arc = 0.0
        n = len(points)
        is_open = math.hypot(points[0][0] - points[-1][0], points[0][1] - points[-1][1]) > 5.0
        seg_count = n if is_open else n - 1
        for i in range(seg_count):
            ax, az = points[i][0], points[i][1]
            bx, bz = points[(i + 1) % n][0], points[(i + 1) % n][1]
            abx = bx - ax
            abz = bz - az
            len_sq = abx * abx + abz * abz
            if len_sq > 1e-9:
                t = max(0.0, min(1.0, ((x - ax) * abx + (z - az) * abz) / len_sq))
            else:
                t = 0.0
            px = ax + t * abx
            pz = az + t * abz
            dist_sq = (x - px) ** 2 + (z - pz) ** 2
            if dist_sq < best_dist_sq:
                best_dist_sq = dist_sq
                best_arc = cum_len[i] + t * math.sqrt(len_sq)

        prog = (best_arc / total_len) % 1.0
        return round(prog, 4), math.sqrt(best_dist_sq)

    def project_point(self, x: float, z: float, points: List[List[float]]) -> float:
        """Returns normalized `spline_progress` in `[0.0, 1.0)` for world `(x, z)`."""
        prog, _ = self.project_point_with_distance(x, z, points)
        return prog

    def enrich_cars(
        self,
        track_id: str,
        outline_points: List[List[float]],
        cars: List[dict],
        player_completed_laps: int = 0,
        player_fallback_pos: int = 0,
        use_spline_ranking: bool = True,
        flag: int = 0,
        snapshot_ts: Optional[float] = None,
    ) -> List[dict]:
        """Projects cars onto track spline, updates lap wraps, ranks positions, and detects pitlane opponents."""
        if not cars:
            return []
        enriched = [dict(c) for c in cars]

        if not use_spline_ranking or len(outline_points) < 3:
            for c in enriched:
                if c.get("is_player") and not c.get("position") and player_fallback_pos > 0:
                    c["position"] = int(player_fallback_pos)
                if "race_number" not in c:
                    c["race_number"] = None
                c["is_in_pit"] = bool(c.get("is_in_pit", False))
            return enriched

        ts_now = float(snapshot_ts) if snapshot_ts is not None else time.time()
        # Green racing statuses (excludes Yellow=2, Black=3, White=4, Checkered=5, Penalty=6)
        is_green_session = int(flag) in (0, 1, 7)

        with self._lock:
            if track_id != self._session_track_id:
                self._session_track_id = track_id
                self._last_progress.clear()
                self.completed_laps.clear()
                self._prev_pos.clear()

            scores: List[Tuple[float, int, dict]] = []
            for idx, c in enumerate(enriched):
                cid = int(c.get("car_id", idx))
                cx = float(c.get("x", 0.0))
                cz = float(c.get("z", 0.0))
                prog, lateral_dist = self.project_point_with_distance(cx, cz, outline_points)
                is_player = bool(c.get("is_player"))

                if cid not in self.completed_laps:
                    self.completed_laps[cid] = int(player_completed_laps)
                elif cid in self._last_progress:
                    prev = self._last_progress[cid]
                    if prev > 0.90 and prog < 0.10:
                        self.completed_laps[cid] += 1

                if is_player:
                    self.completed_laps[cid] = int(player_completed_laps)

                self._last_progress[cid] = prog

                # Instantaneous speed calculation for fallback opponent pitlane heuristic
                speed_kmh: Optional[float] = None
                prev_pos = self._prev_pos.get(cid)
                if prev_pos is not None:
                    dt = ts_now - prev_pos[2]
                    if dt > 0.02:
                        dist_m = math.hypot(cx - prev_pos[0], cz - prev_pos[1])
                        speed_kmh = (dist_m / dt) * 3.6
                        self._prev_pos[cid] = (cx, cz, ts_now)
                    elif dt < 0:
                        self._prev_pos[cid] = (cx, cz, ts_now)
                else:
                    self._prev_pos[cid] = (cx, cz, ts_now)

                pit_source = c.get("pit_source")
                if is_player or pit_source == "udp":
                    c["is_in_pit"] = bool(c.get("is_in_pit", False))
                else:
                    if (
                        is_green_session
                        and speed_kmh is not None
                        and speed_kmh <= 54.0
                        and 10.0 <= lateral_dist <= 45.0
                    ):
                        c["is_in_pit"] = True
                        c["pit_source"] = "spatial_heuristic"
                    else:
                        c["is_in_pit"] = bool(c.get("is_in_pit", False))

                if c.get("normalized_pos") is None:
                    c["normalized_pos"] = prog
                c["spline_progress"] = prog
                if "race_number" not in c:
                    c["race_number"] = None

                total_score = float(self.completed_laps[cid]) + prog
                scores.append((total_score, idx, c))

            ranked = sorted(scores, key=lambda item: item[0], reverse=True)
            for rank_idx, (_score, _orig_idx, car_dict) in enumerate(ranked, start=1):
                if car_dict.get("position_source") == "udp" and car_dict.get("position"):
                    continue
                car_dict["position"] = rank_idx

        return enriched


class TelemetryHub:
    """
    Coordinates reading telemetry from ACC Shared Memory (or Mock provider)
    and broadcasting updates to connected WebSockets.
    """
    def __init__(self, provider: Optional[BaseTelemetryProvider] = None, config: Optional[AppConfig] = None):
        self.config: AppConfig = config or load_config()
        self.provider: BaseTelemetryProvider = provider or create_telemetry_provider(self.config)
        self.active_connections: Set[WebSocket] = set()
        self.track_recorder: TrackSplineRecorder = TrackSplineRecorder()
        self.leaderboard_tracker: SplineLeaderboardTracker = SplineLeaderboardTracker()
        self.latest_snapshot: TelemetrySnapshot = self.provider.get_snapshot()
        self.track_recorder.update(self.latest_snapshot)
        self.is_running: bool = False
        self._task: Optional[asyncio.Task] = None
        self.poll_interval: float = 1.0 / max(1, self.config.telemetry.poll_rate_hz)

        # Rolling circuit trace buffer for the circuit telemetry view
        self.trace_history: List[dict] = []
        self._max_trace_points: int = 200

    def set_provider(self, provider: BaseTelemetryProvider):
        """Allows injecting a mock or live provider during runtime/testing."""
        self.provider = provider
        self.track_recorder.reset_recording()
        self.leaderboard_tracker.reset()
        self.latest_snapshot = self.provider.get_snapshot()
        self.track_recorder.update(self.latest_snapshot)

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.add(websocket)
        # Immediately send the latest snapshot upon connection
        await websocket.send_json(self.serialize_snapshot(self.latest_snapshot))

    def disconnect(self, websocket: WebSocket):
        self.active_connections.discard(websocket)

    def serialize_snapshot(self, snap: TelemetrySnapshot) -> dict:
        track_id = getattr(snap, "track_id", "") or TrackSplineRecorder.sanitize_track_id(snap.track)
        outline_info = self.track_recorder.get_outline_payload(track_id)
        enriched_cars = self.leaderboard_tracker.enrich_cars(
            track_id=track_id,
            outline_points=outline_info["track_outline"],
            cars=list(getattr(snap, "cars", []) or []),
            player_completed_laps=int(snap.completed_laps),
            player_fallback_pos=int(snap.position),
            use_spline_ranking=bool(outline_info["track_outline_saved"]),
            flag=int(snap.flag),
            snapshot_ts=float(snap.timestamp),
        )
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
            "throttle_input": round(getattr(snap, "throttle_input", 0.0), 2),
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
            "track_id": track_id,
            "is_live": snap.is_live,
            "is_in_pit": snap.is_in_pit,
            "pit_window_status": snap.pit_window_status,
            "gap_ahead": round(snap.gap_ahead, 2),
            "gap_behind": round(snap.gap_behind, 2),
            "road_temp": round(getattr(snap, "road_temp", 30.0), 1),
            "air_temp": round(getattr(snap, "air_temp", 24.0), 1),
            "normalized_car_position": getattr(snap, "normalized_car_position", 0.0),
            "cars": enriched_cars,
            "track_outline": outline_info["track_outline"],
            "track_outline_live": outline_info["track_outline_live"],
            "track_outline_saved": outline_info["track_outline_saved"],
            "is_track_mapped": outline_info["is_track_mapped"],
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
                self.track_recorder.update(snap)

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


@app.get("/api/tracks")
async def get_tracks():
    tracks_dir = telemetry_hub.track_recorder.tracks_dir
    saved = []
    if tracks_dir.exists():
        saved = sorted(p.stem for p in tracks_dir.glob("*.json"))
    snap = telemetry_hub.latest_snapshot
    return {
        "tracks": saved,
        "active_track_id": getattr(snap, "track_id", "") or "",
        "cars": list(getattr(snap, "cars", []) or []),
    }


@app.get("/api/tracks/{track_id}")
async def get_track_outline(track_id: str):
    snap = telemetry_hub.latest_snapshot
    info = telemetry_hub.track_recorder.get_outline_payload(track_id)
    return {
        "track_id": TrackSplineRecorder.sanitize_track_id(track_id),
        "saved": info["track_outline_saved"],
        "is_track_mapped": info["is_track_mapped"],
        "track_outline": info["track_outline"],
        "track_outline_live": info["track_outline_live"],
        "cars": list(getattr(snap, "cars", []) or []),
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
            const hasOutline = Array.isArray(d.track_outline) && d.track_outline.length >= 2;
            const hasCars = Array.isArray(d.cars) && d.cars.length > 0;
            if (hasOutline || hasCars) {
              body = `<div class="row" style="margin-bottom:2px"><span class="lbl val-orange">TRACK MAP</span><span class="lbl">${(d.track||'ACC').toUpperCase()}</span></div><canvas id="ov-map-canvas" style="width:100%;height:78%;display:block"></canvas>`;
            } else {
              const pathD = getTrackSvgPath(d.track);
              const norm = Math.max(0, Math.min(1, typeof d.normalized_car_position === 'number' ? d.normalized_car_position : 0));
              body = `<div class="row" style="margin-bottom:2px"><span class="lbl val-orange">TRACK MAP</span><span class="lbl">${(d.track||'ACC').toUpperCase()}</span></div><svg viewBox="0 0 260 165" style="width:100%;height:78%"><path id="ov-map-path" d="${pathD}" fill="none" stroke="#242933" stroke-width="8" stroke-linecap="round" stroke-linejoin="round"/><path d="${pathD}" fill="none" stroke="#3A4252" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/><circle id="ov-map-dot" cx="55" cy="130" r="6" fill="#00D8FF" stroke="#F4F6F9" stroke-width="2" data-norm="${norm}"/></svg>`;
            }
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

      const mapCanvas = document.getElementById('ov-map-canvas');
      if (mapCanvas) {
        const cw = mapCanvas.clientWidth || 220;
        const ch = mapCanvas.clientHeight || 130;
        const dpr = window.devicePixelRatio || 1;
        mapCanvas.width = Math.max(1, Math.round(cw * dpr));
        mapCanvas.height = Math.max(1, Math.round(ch * dpr));
        const ctx = mapCanvas.getContext('2d');
        if (ctx) {
          ctx.scale(dpr, dpr);
          const pts = Array.isArray(d.track_outline) ? d.track_outline : [];
          const cars = Array.isArray(d.cars) ? d.cars : [];
          const allCoords = pts.concat(cars.map(c => [c.x, c.z]));
          if (allCoords.length > 0) {
            let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
            for (const p of allCoords) {
              if (p[0] < minX) minX = p[0];
              if (p[0] > maxX) maxX = p[0];
              if (p[1] < minZ) minZ = p[1];
              if (p[1] > maxZ) maxZ = p[1];
            }
            const pad = 14;
            const spanX = Math.max(80, maxX - minX);
            const spanZ = Math.max(80, maxZ - minZ);
            const scale = Math.min((cw - pad * 2) / spanX, (ch - pad * 2) / spanZ);
            const offX = (cw - (maxX - minX) * scale) / 2 - minX * scale;
            const offZ = (ch - (maxZ - minZ) * scale) / 2 - minZ * scale;
            const toXY = (x, z) => [x * scale + offX, z * scale + offZ];

            if (pts.length >= 2) {
              const isMapped = Boolean(d.is_track_mapped !== undefined ? d.is_track_mapped : d.track_outline_saved);
              ctx.lineCap = 'round';
              ctx.lineJoin = 'round';
              ctx.beginPath();
              const [sx, sy] = toXY(pts[0][0], pts[0][1]);
              ctx.moveTo(sx, sy);
              for (let i = 1; i < pts.length; i++) {
                const [px, py] = toXY(pts[i][0], pts[i][1]);
                ctx.lineTo(px, py);
              }
              if (isMapped) {
                ctx.closePath();
                ctx.strokeStyle = '#242933';
                ctx.lineWidth = 7;
                ctx.stroke();
                ctx.strokeStyle = '#3A4252';
                ctx.lineWidth = 2;
                ctx.stroke();
              } else {
                ctx.save();
                ctx.setLineDash([5, 4]);
                ctx.strokeStyle = 'rgba(0, 216, 255, 0.40)';
                ctx.lineWidth = 2.5;
                ctx.stroke();
                ctx.restore();
              }
            }

            const player = cars.find(c => c.is_player);
            for (const c of cars) {
              if (c.is_player) continue;
              const [cx, cy] = toXY(c.x, c.z);
              const isBattle = (typeof c.gap_s === 'number' && Math.abs(c.gap_s) <= 1.5) || (player && Math.hypot(c.x - player.x, c.z - player.z) < 55);
              ctx.beginPath();
              ctx.arc(cx, cy, 3.2, 0, Math.PI * 2);
              ctx.fillStyle = isBattle ? '#FF1E27' : '#949BA8';
              ctx.fill();
            }
            if (player) {
              const [px, py] = toXY(player.x, player.z);
              ctx.beginPath();
              ctx.arc(px, py, 4.5, 0, Math.PI * 2);
              ctx.fillStyle = '#00D8FF';
              ctx.fill();
              ctx.strokeStyle = '#F4F6F9';
              ctx.lineWidth = 1.5;
              ctx.stroke();
            }
          }
        }
      }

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
