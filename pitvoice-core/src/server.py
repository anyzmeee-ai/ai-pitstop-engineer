"""
RaceEngAI: Web Bridge Server & Real-Time Telemetry Streaming.
FastAPI and WebSocket bridge connecting ACC Shared Memory to the Web Dashboard.
"""

import asyncio
import base64
import bisect
from contextlib import asynccontextmanager
import ctypes
import ipaddress
import json
import logging
import logging.handlers
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import threading
from typing import Dict, List, Optional, Set, Tuple
import time

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# Resolve project directories
_SRC_DIR = Path(__file__).resolve().parent
_CORE_DIR = _SRC_DIR.parent
_PROJECT_ROOT = _CORE_DIR.parent

import sys
if str(_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(_CORE_DIR))

from pydantic import BaseModel

from src.config import (
    load_config,
    save_config,
    AppConfig,
    ALWAYS_ON_DUCK_VOLUME,
    DEFAULT_DUCKING_PROCESSES,
    VALID_LOCAL_KOKORO_VOICES,
    VoiceProfile,
    _as_bool,
    _normalize_process_list,
    atomic_write_text,
    get_active_voice_profile,
    get_bundle_dir,
    get_sessions_dir,
    get_spotter_cache_dir,
    get_tracks_dir as resolve_tracks_dir,
    get_overlay_layout_path,
    get_user_data_dir,
    is_persistent_user_data_mode,
    normalize_engineer_style,
    normalize_local_kokoro_voice,
    normalize_tts_engine,
    normalize_ui_language,
    save_env_key,
)
from src.telemetry import (
    BaseTelemetryProvider,
    TelemetrySnapshot,
    create_telemetry_provider,
    MockTelemetryProvider,
    LiveSharedMemoryProvider
)
from src.audio_io import (
    AudioDucker,
    AudioPlayer,
    RadioAudioQueue,
    RadioDSPFilter,
    RadioSquelchSynthesizer,
    encode_pcm16_wav_bytes,
    list_audio_devices,
    process_tts_mp3_bytes,
    process_tts_pcm_samples,
    read_cached_wav_base64,
    resolve_input_device_index,
    resolve_output_device_index,
    sanitize_audio_device_config,
    write_cached_wav_from_base64,
)
from src.session_recorder import SessionRecorder
from src.engineer import RaceEngineer, normalize_for_speech
from src.speech import (
    CLOUD_PREVIEW_SAMPLE_FILES,
    DEFAULT_LOCAL_PREVIEW_TEXT,
    DualTTSEngine,
    EdgeTTSWrapper,
    GroqSTT,
    OFFLINE_RADIO_MESSAGE,
    get_voice_preview_cache_path,
    is_network_offline_error,
    prewarm_local_async,
)
from src.proactive_watcher import (
    ProactiveAlert,
    ProactiveWatcher,
    RadioCoordinator,
    RadioState,
)
from src.spotter import (
    SPOTTER_TTS_RATE,
    SPOTTER_VOLUME_SCALE,
    SpotterAudioCache,
    SpotterCallout,
    SpotterEngine,
    create_spotter_dsp_filter,
    resolve_spotter_voice,
)
from src.qr_svg import generate_qr_svg

logger = logging.getLogger("raceeng.server")
_raceeng_logger = logging.getLogger("raceeng")
_raceeng_logger.setLevel(logging.INFO)
if not os.environ.get("PYTEST_CURRENT_TEST") and not _raceeng_logger.handlers:
    _stream_handler = logging.StreamHandler()
    _stream_handler.setLevel(logging.INFO)
    _stream_handler.setFormatter(logging.Formatter("%(asctime)s.%(msecs)03d %(message)s", "%H:%M:%S"))
    _raceeng_logger.addHandler(_stream_handler)
    try:
        _log_file_path = get_user_data_dir() / "raceengai.log"
        _log_file_path.parent.mkdir(parents=True, exist_ok=True)
        _file_handler = logging.handlers.RotatingFileHandler(
            str(_log_file_path),
            maxBytes=2 * 1024 * 1024,
            backupCount=2,
            encoding="utf-8",
        )
        _file_handler.setLevel(logging.INFO)
        _file_handler.setFormatter(
            logging.Formatter("%(asctime)s.%(msecs)03d [%(levelname)s] %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S")
        )
        _raceeng_logger.addHandler(_file_handler)
    except Exception:
        pass


async def _send_to_connections(conns: Dict[WebSocket, asyncio.AbstractEventLoop], payload: dict) -> None:
    """Broadcasts JSON payload across main and secondary LAN companion WebSocket loops."""
    if not conns:
        return
    try:
        current_loop = asyncio.get_running_loop()
    except RuntimeError:
        current_loop = None

    dead = []
    for ws, ws_loop in list(conns.items()):
        try:
            if ws_loop is current_loop or ws_loop is None:
                await ws.send_json(payload)
            elif ws_loop.is_closed():
                dead.append(ws)
            else:
                fut = asyncio.run_coroutine_threadsafe(ws.send_json(payload), ws_loop)

                def _on_done(f, _ws=ws):
                    try:
                        f.result()
                    except Exception:
                        conns.pop(_ws, None)

                fut.add_done_callback(_on_done)
        except Exception:
            dead.append(ws)
    for d in dead:
        conns.pop(d, None)


class RadioQueryRequest(BaseModel):
    query: str
    language: str = "en"
    driver_name: str = "Driver"
    engineer_name: str = "Alex"
    voice: Optional[str] = None
    speaking_speed: float = 1.05
    generate_audio: bool = True
    client_turn_id: Optional[str] = None


class RadioGreetingRequest(BaseModel):
    driver_name: Optional[str] = None
    speaking_speed: Optional[float] = None
    generate_audio: bool = True
    play_backend: bool = False


class RadioTTSRequest(BaseModel):
    text: str
    voice: str = "en-GB-RyanNeural"
    tts_engine: Optional[str] = None
    speaking_speed: float = 1.05


class VoicePreviewRequest(BaseModel):
    tts_engine: Optional[str] = None
    voice_id: Optional[str] = None
    voice: Optional[str] = None
    speaking_speed: float = 1.05
    driver_name: Optional[str] = None
    engineer_name: Optional[str] = None
    text: Optional[str] = None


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

            input_dev = getattr(getattr(telemetry_hub.config, "audio", None), "input_device_index", None)
            try:
                self._rec_stream = sd.InputStream(
                    samplerate=16000,
                    channels=1,
                    dtype="float32",
                    device=input_dev,
                    callback=_cb,
                )
            except Exception:
                if input_dev is None:
                    raise
                self._rec_stream = sd.InputStream(
                    samplerate=16000,
                    channels=1,
                    dtype="float32",
                    device=None,
                    callback=_cb,
                )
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
            import numpy as np
            audio_np = np.concatenate(self._rec_chunks, axis=0).flatten()
            buf, trimmed_dur = encode_pcm16_wav_bytes(audio_np, sample_rate=16000, trim_silence=True)
            return buf, max(trimmed_dur, duration_s if len(audio_np) >= 6400 else trimmed_dur)
        except Exception:
            return None, duration_s

    def _play_radio_beep(self, mode: str = "open"):
        """Plays a crisp radio notification beep on the configured output device."""
        try:
            audio_cfg = getattr(self.hub.config, "audio", None)
            sr = int(getattr(audio_cfg, "playback_sample_rate", 24000) or 24000)
            beep_vol = float(getattr(audio_cfg, "beep_volume", 1.0) if audio_cfg is not None else 1.0)
            radio_vol = float(getattr(audio_cfg, "radio_volume", 1.35) if audio_cfg is not None else 1.35)
            if radio_vol <= 0.0:
                return
            if mode == "close":
                pcm = RadioSquelchSynthesizer.generate_ptt_close_beep(
                    sample_rate=sr, beep_volume=beep_vol, radio_volume=radio_vol
                )
            else:
                pcm = RadioSquelchSynthesizer.generate_ptt_open_beep(
                    sample_rate=sr, beep_volume=beep_vol, radio_volume=radio_vol
                )
            if len(pcm) > 0:
                self.hub.player.play(pcm, sr, blocking=False)
        except Exception:
            pass

    def _play_pcm_native_blocking(self, pcm_data, sample_rate: int):
        """Plays DSP-processed speech buffer cleanly through AudioPlayer."""
        try:
            if pcm_data is not None and len(pcm_data) > 0:
                self.hub.player.play(pcm_data, int(sample_rate), blocking=True)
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
                if getattr(self.hub.stt, "last_error_offline", False):
                    await self.hub.broadcast({
                        "type": "radio_status",
                        "offline": True,
                        "message": OFFLINE_RADIO_MESSAGE,
                    })
                await self.hub.broadcast({"type": "ptt_state", "state": "IDLE"})
                return

            prof = dict(self.profile)
            active_profile = self.hub.get_active_voice_profile()
            res = await self.hub.process_and_stream_ptt_query(
                query=text.strip(),
                language=active_profile.language,
                driver_name=str(prof.get("driver_name") or getattr(self.hub.config.ui, "driver_name", "Driver") or "Driver"),
                engineer_name=active_profile.display_name,
                voice=active_profile.voice_id,
                speaking_speed=float(prof.get("speaking_speed") or 1.05),
            )
            reply_text = res.get("reply") or ""
            if reply_text and getattr(self.hub, "proactive_watcher", None) is not None:
                snap = globals().get("telemetry_hub").latest_snapshot if "telemetry_hub" in globals() else None
                self.hub.proactive_watcher.notify_ptt_completed(
                    completed_laps=getattr(snap, "completed_laps", None)
                )
        except Exception:
            pass
        finally:
            try:
                await asyncio.to_thread(self.hub.ducker.release_duck, "global_ptt")
            except Exception:
                pass
            await self.hub.broadcast({"type": "ptt_state", "state": "IDLE"})

    def _emit(self, action: str):
        if not self._loop or self._loop.is_closed():
            return
        if action == "start":
            self.hub.cancel_pending_greeting("global_ptt_start")
            with self._lock:
                if self._handling_bg_ptt:
                    return  # already recording
                self._handling_bg_ptt = True
            try:
                # Barge-in only preempts earlier Engineer chatter, NEVER safety-critical Spotter calls
                spotter_active = (self.hub.audio_queue.current_channel == "spotter")
                if not spotter_active and self.hub.audio_queue.is_playing:
                    self.hub.player.stop()
                self.hub.ducker.acquire_duck("global_ptt")
                if not spotter_active and not self.hub.audio_queue.is_playing:
                    self._play_radio_beep("open")
                self._start_backend_recording()
                asyncio.run_coroutine_threadsafe(
                    self.hub.broadcast({"type": "ptt_state", "state": "DRIVER_SPEAKING"}),
                    self._loop,
                )
            except Exception:
                with self._lock:
                    self._handling_bg_ptt = False
                self.hub.ducker.release_duck("global_ptt")
        elif action == "stop":
            with self._lock:
                if not self._handling_bg_ptt:
                    return
                self._handling_bg_ptt = False
            if self.hub.audio_queue.current_channel != "spotter" and not self.hub.audio_queue.is_playing:
                self._play_radio_beep("close")
            wav_io, duration_s = self._stop_backend_recording()
            try:
                asyncio.run_coroutine_threadsafe(
                    self._process_background_ptt(wav_io, duration_s),
                    self._loop,
                )
            except Exception:
                self.hub.ducker.release_duck("global_ptt")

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
    Manages push-to-talk states, driver queries, WASAPI game audio ducking,
    and DSP-processed AI race engineer voice synthesis.
    """
    def __init__(self, config: Optional[AppConfig] = None):
        self.config: AppConfig = config or load_config()
        sanitize_audio_device_config(getattr(self.config, "audio", None))
        self.tts: DualTTSEngine = DualTTSEngine(getattr(self.config.audio, "playback_sample_rate", 24000))
        self.engineer: RaceEngineer = RaceEngineer(self.config, local_tts=self.tts.local)
        self.stt: GroqSTT = GroqSTT(self.config.ai)
        self.ducker: AudioDucker = AudioDucker(self.config.ducking)
        self.dsp: RadioDSPFilter = RadioDSPFilter(
            bandpass_low=int(self.config.dsp.bandpass_low_hz),
            bandpass_high=int(self.config.dsp.bandpass_high_hz),
            saturation_gain=float(self.config.dsp.saturation_gain),
            static_gain=float(self.config.dsp.radio_static_gain) if self.config.dsp.enabled else 0.0,
        )
        self.squelch: RadioSquelchSynthesizer = RadioSquelchSynthesizer()
        self.player: AudioPlayer = AudioPlayer(output_device=self.config.audio.output_device_index)
        self.audio_queue: RadioAudioQueue = RadioAudioQueue(
            player=self.player,
            ducker=self.ducker,
            inter_clip_gap_s=0.15,
        )
        self.spotter_engine: SpotterEngine = SpotterEngine()
        self.spotter_dsp: RadioDSPFilter = create_spotter_dsp_filter()
        self.spotter_cache: SpotterAudioCache = SpotterAudioCache(
            cache_dir=get_spotter_cache_dir(),
            sample_rate=int(getattr(self.config.audio, "playback_sample_rate", 24000) or 24000),
        )
        self.proactive_watcher: ProactiveWatcher = ProactiveWatcher(
            self.config.proactive_watcher,
            race_updates_config=self.config.race_updates,
            telemetry_config=self.config.telemetry,
            safety_guard_config=self.config.safety_guard,
        )
        self._periodic_update_in_flight: bool = False
        self._last_spotter_active_ts: float = 0.0
        self._spotter_warm_task: Optional[asyncio.Task] = None
        self._greeting_generation: int = 0
        self._radio_msg_seq: int = 0
        self.active_connections: Dict[WebSocket, asyncio.AbstractEventLoop] = {}
        self.current_state: str = "IDLE"
        self.latest_radio_text: str = "Radio standby..."
        self.latest_engineer_name: str = get_active_voice_profile(self.config, local_tts=self.tts.local).display_name
        self.speaking_until_ts: float = 0.0
        self.radio_history: List[dict] = []

    def get_active_voice_profile(self) -> VoiceProfile:
        """Centralized active VoiceProfile resolved dynamically from live config + local runtime state."""
        return get_active_voice_profile(self.config, local_tts=self.tts.local)

    def cancel_pending_greeting(self, reason: str = "") -> int:
        """Invalidates any in-flight startup greeting and drops queued greeting audio."""
        self._greeting_generation += 1
        dropped = 0
        if getattr(self, "audio_queue", None) is not None:
            try:
                dropped = self.audio_queue.cancel_channel("greeting", stop_current=True)
            except Exception:
                dropped = 0
        if reason:
            logger.info(
                "[RADIO-DISPATCH] Cancelled pending greeting (%s) gen=%s dropped=%s",
                reason,
                self._greeting_generation,
                dropped,
            )
        return self._greeting_generation

    def _next_radio_msg_id(self) -> str:
        self._radio_msg_seq += 1
        return f"rad_{int(time.time() * 1000)}_{self._radio_msg_seq}"

    def sync_audio_config(self) -> None:
        """Synchronizes live AudioDucker, RadioDSPFilter, DualTTSEngine, SpotterAudioCache, and AudioPlayer with config."""
        sr = int(getattr(self.config.audio, "playback_sample_rate", 24000) or 24000)
        self.ducker.config = self.config.ducking
        self.dsp.bandpass_low = int(self.config.dsp.bandpass_low_hz)
        self.dsp.bandpass_high = int(self.config.dsp.bandpass_high_hz)
        self.dsp.saturation_gain = float(self.config.dsp.saturation_gain)
        self.dsp.static_gain = float(self.config.dsp.radio_static_gain) if self.config.dsp.enabled else 0.0
        self.player.output_device = self.config.audio.output_device_index
        self.tts.sync_sample_rate(sr)
        if normalize_tts_engine(getattr(self.config.ai, "tts_engine", "cloud")) != "local":
            self.tts.local.unload(delay_s=getattr(self.tts.local, "idle_unload_delay_s", 180.0))
        else:
            self.tts.local.cancel_idle_unload()
        self.spotter_cache.sample_rate = sr
        if getattr(self, "proactive_watcher", None) is not None:
            self.proactive_watcher.config = self.config.proactive_watcher
            self.proactive_watcher.race_updates_config = self.config.race_updates
            self.proactive_watcher.telemetry_config = self.config.telemetry
            self.proactive_watcher.safety_guard.config = self.config.safety_guard
        if getattr(self, "engineer", None) is not None:
            self.engineer.config = self.config
            self.engineer._local_tts = self.tts.local
            self.engineer.sync_config()
        self.latest_engineer_name = self.get_active_voice_profile().display_name

    async def warm_spotter_cache_async(self, *, delay_s: float = 0.25) -> int:
        """Pre-synthesizes short spotter phrases cleanly in the background without blocking previews."""
        try:
            if delay_s > 0:
                await asyncio.sleep(delay_s)
            ui_cfg = getattr(self.config, "ui", None)
            if ui_cfg is not None and not bool(getattr(ui_cfg, "spotter_enabled", True)):
                return 0
            voice = resolve_spotter_voice(self.config, local_tts=self.tts.local)
            style = getattr(ui_cfg, "spotter_style", "classic") if ui_cfg else "classic"
            return await self.spotter_cache.warm_voice_style(
                self.tts,
                voice,
                style,
                rate=SPOTTER_TTS_RATE,
            )
        except asyncio.CancelledError:
            return 0
        except Exception:
            logger.exception("[SPOTTER] Cache warmup failed")
            return 0

    def trigger_spotter_warmup_background(self, *, delay_s: float = 0.25) -> None:
        """Schedules low-priority background spotter warm-up, superseding prior warmup tasks."""
        prev = getattr(self, "_spotter_warm_task", None)
        if prev is not None and not prev.done():
            prev.cancel()
        try:
            self._spotter_warm_task = asyncio.create_task(self.warm_spotter_cache_async(delay_s=delay_s))
        except Exception:
            pass

    async def enqueue_spotter_callout(self, callout: SpotterCallout) -> None:
        """Resolves warm-filtered spotter PCM (no radio beeps) and schedules at priority=0."""
        try:
            radio_vol = float(getattr(self.config.audio, "radio_volume", 1.35))
            if radio_vol <= 0.0:
                return
            dsp_enabled = bool(getattr(self.config.dsp, "enabled", True))
            res = self.spotter_cache.get_processed_pcm(
                callout.phrase_key,
                callout.voice,
                callout.style,
                dsp=self.spotter_dsp,
                radio_volume=radio_vol,
                dsp_enabled=dsp_enabled,
                volume_scale=SPOTTER_VOLUME_SCALE,
            )
            if res is None:
                # Cache miss: synthesize this single phrase at calm +8% rate & cache cleanly
                await self.spotter_cache.warm_voice_style(
                    self.tts,
                    callout.voice,
                    callout.style,
                    rate=SPOTTER_TTS_RATE,
                    phrase_keys=[callout.phrase_key],
                )
                res = self.spotter_cache.get_processed_pcm(
                    callout.phrase_key,
                    callout.voice,
                    callout.style,
                    dsp=self.spotter_dsp,
                    radio_volume=radio_vol,
                    dsp_enabled=dsp_enabled,
                    volume_scale=SPOTTER_VOLUME_SCALE,
                )

            if res is None:
                logger.warning(
                    "[SPOTTER] Audio unavailable for '%s' (voice=%s); skipping harsh beep fallback",
                    callout.phrase_key,
                    callout.voice,
                )
                return

            pcm, sr = res
            if pcm is None or len(pcm) == 0:
                return

            logger.info("[SPOTTER] Callout '%s' -> %s (%s)", callout.text, callout.state, callout.calls_mode)
            self._last_spotter_active_ts = time.time()
            self.audio_queue.enqueue(
                pcm,
                sr,
                channel="spotter",
                text=callout.text,
                priority=0,
                max_age_s=2.0,
            )
            spotter_engine_name = "local" if callout.voice in VALID_LOCAL_KOKORO_VOICES else "cloud"
            await self.broadcast({
                "type": "spotter_callout",
                "id": self._next_radio_msg_id(),
                "role": "spotter",
                "sender": "Spotter",
                "engine": spotter_engine_name,
                "voice_id": callout.voice,
                "text": callout.text,
                "timestamp": time.strftime("%H:%M:%S"),
                "source": "spotter",
                "state": callout.state,
                "phrase_key": callout.phrase_key,
            })
        except Exception:
            logger.exception("[SPOTTER] enqueue_spotter_callout failed")

    async def enqueue_periodic_update(self, alert: ProactiveAlert) -> None:
        """Synthesizes a deterministic periodic check-in and plays it at low priority (priority=2)."""
        if getattr(self, "_periodic_update_in_flight", False):
            return
        self._periodic_update_in_flight = True
        try:
            ui_cfg = getattr(self.config, "ui", None)
            profile = self.get_active_voice_profile()
            eng_name = profile.display_name
            drv_name = str(getattr(ui_cfg, "driver_name", "Driver") or "Driver")
            speaking_speed = float(getattr(ui_cfg, "speaking_speed", 1.05) or 1.05)
            radio_vol = float(getattr(self.config.audio, "radio_volume", 1.35))
            voice = profile.voice_id

            logger.info(
                "[RADIO-DISPATCH] source=proactive engine=%s voice_id=%s speaker=%s",
                profile.engine,
                profile.voice_id,
                eng_name,
            )

            now_ts_str = time.strftime("%H:%M:%S")
            payload = {
                "type": "engineer_reply",
                "id": self._next_radio_msg_id(),
                "role": "engineer",
                "sender": eng_name,
                "engine": profile.engine,
                "voice_id": profile.voice_id,
                "text": alert.message_text,
                "timestamp": now_ts_str,
                "source": "proactive_update",
                "engineer_name": eng_name,
                "driver_name": drv_name,
                "tag": "UPDATE",
                "is_proactive_update": True,
                "event_type": alert.event_type,
            }

            pcm_audio = None
            pcm_sr = int(getattr(self.config.audio, "playback_sample_rate", 24000) or 24000)
            if radio_vol > 0.0:
                try:
                    pcm_audio, pcm_sr, _b64 = await self.synthesize_processed_radio(
                        alert.message_text,
                        voice,
                        speaking_speed=speaking_speed,
                        include_squelch=True,
                    )
                except Exception:
                    logger.exception("[PROACTIVE] TTS synthesis failed for periodic update")
                    pcm_audio = None

            # Abort silently if driver pressed PTT during TTS synthesis
            if self.current_state in ("DRIVER_SPEAKING", "PROCESSING", "ENGINEER_SPEAKING"):
                logger.info("[PROACTIVE] Cancelled update before playback because PTT state=%s", self.current_state)
                return
            if getattr(globals().get("global_ptt_listener"), "_handling_bg_ptt", False):
                logger.info("[PROACTIVE] Cancelled update before playback because global PTT is active")
                return

            if pcm_audio is not None and len(pcm_audio) > 0:
                loop = asyncio.get_running_loop()
                play_done = asyncio.Event()
                _broadcast_fut = [None]

                def _on_update_start():
                    if not loop.is_closed():
                        _broadcast_fut[0] = asyncio.run_coroutine_threadsafe(self.broadcast(payload), loop)

                def _on_update_done(_played: bool):
                    if not loop.is_closed():
                        loop.call_soon_threadsafe(play_done.set)

                self.audio_queue.enqueue(
                    pcm_audio,
                    pcm_sr,
                    channel="update",
                    text=alert.message_text,
                    priority=2,
                    max_age_s=15.0,
                    on_start=_on_update_start,
                    on_complete=_on_update_done,
                )
                await play_done.wait()
                if _broadcast_fut[0] is not None:
                    await asyncio.wrap_future(_broadcast_fut[0])
            else:
                logger.info("[PROACTIVE] Broadcasting text-only periodic update (no TTS PCM)")
                await self.broadcast(payload)
        except Exception:
            logger.exception("[PROACTIVE] enqueue_periodic_update failed")
        finally:
            self._periodic_update_in_flight = False

    def _build_radio_entry(
        self,
        *,
        role: str,
        sender: str,
        text: str,
        source: str,
        engine: str = "",
        voice_id: str = "",
        tag: Optional[str] = None,
        timestamp: Optional[str] = None,
        msg_id: Optional[str] = None,
    ) -> dict:
        entry = {
            "id": str(msg_id or self._next_radio_msg_id()),
            "role": str(role or "engineer"),
            "sender": str(sender or self.get_active_voice_profile().display_name),
            "engine": str(engine or ""),
            "voice_id": str(voice_id or ""),
            "text": str(text or ""),
            "timestamp": str(timestamp or time.strftime("%H:%M:%S")),
            "source": str(source or "ptt_engineer"),
        }
        if tag:
            entry["tag"] = str(tag)
        return entry

    def _record_history(
        self,
        *,
        role: str,
        sender: str,
        text: str,
        source: str,
        engine: str = "",
        voice_id: str = "",
        tag: Optional[str] = None,
        timestamp: Optional[str] = None,
        msg_id: Optional[str] = None,
    ) -> Optional[dict]:
        if not text:
            return None
        entry = self._build_radio_entry(
            role=role,
            sender=sender,
            text=text,
            source=source,
            engine=engine,
            voice_id=voice_id,
            tag=tag,
            timestamp=timestamp,
            msg_id=msg_id,
        )
        self.radio_history.append(entry)
        if len(self.radio_history) > 50:
            self.radio_history = self.radio_history[-50:]
        return entry

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.active_connections[ws] = asyncio.get_running_loop()

    def disconnect(self, ws: WebSocket):
        self.active_connections.pop(ws, None)

    async def broadcast(self, message: dict):
        msg_type = message.get("type")
        if msg_type == "ptt_state":
            self.current_state = str(message.get("state") or "IDLE")
        elif msg_type in ("engineer_reply", "radio_message"):
            profile = self.get_active_voice_profile()
            role = str(message.get("role") or "engineer")
            eng_name = str(message.get("sender") or message.get("engineer_name") or profile.display_name)
            drv_name = str(message.get("driver_name") or "Driver")
            msg_engine = str(message.get("engine") or profile.engine)
            msg_voice_id = str(message.get("voice_id") or profile.voice_id)
            msg_ts = str(message.get("timestamp") or time.strftime("%H:%M:%S"))
            msg_source = str(message.get("source") or ("proactive_update" if message.get("is_proactive_update") else "ptt_engineer"))
            message.setdefault("role", role)
            message.setdefault("sender", eng_name)
            message.setdefault("engine", msg_engine)
            message.setdefault("voice_id", msg_voice_id)
            message.setdefault("timestamp", msg_ts)
            message.setdefault("source", msg_source)
            message.setdefault("engineer_name", eng_name)
            message.setdefault("driver_name", drv_name)
            if not message.get("id"):
                message["id"] = self._next_radio_msg_id()

            if message.get("user_text") and not message.get("_skip_user_record"):
                self._record_history(
                    role="driver",
                    sender=drv_name,
                    text=str(message["user_text"]),
                    source="ptt_user",
                    engine="",
                    voice_id="",
                    timestamp=msg_ts,
                )
            reply_txt = message.get("text") or message.get("reply")
            if reply_txt and not message.get("_skip_history_record"):
                self.latest_radio_text = str(reply_txt)
                if role == "engineer":
                    self.latest_engineer_name = eng_name
                self.speaking_until_ts = time.time() + max(2.0, min(8.0, len(self.latest_radio_text) * 0.065))
                self._record_history(
                    role=role,
                    sender=eng_name,
                    text=self.latest_radio_text,
                    source=msg_source,
                    engine=msg_engine,
                    voice_id=msg_voice_id,
                    tag=message.get("tag"),
                    timestamp=msg_ts,
                    msg_id=message["id"],
                )
        elif msg_type == "spotter_callout" and message.get("text"):
            msg_ts = str(message.get("timestamp") or time.strftime("%H:%M:%S"))
            message.setdefault("role", "spotter")
            message.setdefault("sender", "Spotter")
            message.setdefault("timestamp", msg_ts)
            message.setdefault("source", "spotter")
            if not message.get("id"):
                message["id"] = self._next_radio_msg_id()
            if not message.get("_skip_history_record"):
                self._record_history(
                    role="spotter",
                    sender=str(message["sender"]),
                    text=str(message["text"]),
                    source="spotter",
                    engine=str(message.get("engine") or ""),
                    voice_id=str(message.get("voice_id") or ""),
                    timestamp=msg_ts,
                    msg_id=message["id"],
                )

        clean_payload = {k: v for k, v in message.items() if not str(k).startswith("_")}
        await _send_to_connections(self.active_connections, clean_payload)

    async def handle_ptt(self, action: str):
        if action == "ptt_start":
            self.cancel_pending_greeting("ws_ptt_start")
            self.current_state = "DRIVER_SPEAKING"
            await asyncio.to_thread(self.ducker.acquire_duck, "ws_ptt")
            await self.broadcast({"type": "ptt_state", "state": "DRIVER_SPEAKING"})
        elif action == "ptt_stop":
            self.current_state = "PROCESSING"
            await self.broadcast({"type": "ptt_state", "state": "PROCESSING"})
        elif action == "ptt_done":
            await asyncio.to_thread(self.ducker.release_duck, "ws_ptt")
            self.current_state = "IDLE"
            await self.broadcast({"type": "ptt_state", "state": "IDLE"})

    def _resolve_voices_and_engine(
        self,
        *,
        language: Optional[str] = None,
        voice: Optional[str] = None,
        engine_pref: Optional[str] = None,
        local_voice: Optional[str] = None,
    ) -> Tuple[str, str, str, str]:
        profile = self.get_active_voice_profile()
        lang = str(language or profile.language or "en").lower()
        pref = normalize_tts_engine(engine_pref or profile.engine)
        raw_voice = str(voice or "").strip()
        explicit_local = raw_voice if raw_voice in VALID_LOCAL_KOKORO_VOICES else None

        if raw_voice and not explicit_local:
            cloud_voice = raw_voice
        elif lang.startswith("id"):
            cloud_voice = (
                self.config.ai.tts_voice_id
                if (self.config.ai.tts_voice_id and "id-ID" in self.config.ai.tts_voice_id)
                else "id-ID-ArdiNeural"
            )
        else:
            cloud_voice = self.config.ai.tts_voice_en or "en-GB-RyanNeural"

        loc_voice = normalize_local_kokoro_voice(
            local_voice or explicit_local or (profile.voice_id if profile.engine == "local" else getattr(self.config.ai, "tts_voice_local", "bm_george"))
        )
        return lang, pref, cloud_voice, loc_voice

    async def dispatch_startup_greeting(
        self,
        *,
        driver_name: Optional[str] = None,
        speaking_speed: Optional[float] = None,
        generate_audio: bool = True,
        play_backend: bool = False,
    ) -> dict:
        """
        Generates and logs the opening session greeting through the centralized VoiceProfile.
        Waits on `_kokoro_lock` when Local Kokoro files exist on disk, and aborts cleanly if
        engine/voice switches or PTT triggers before playback.
        """
        gen = self._greeting_generation
        ui_cfg = getattr(self.config, "ui", None)
        profile = self.get_active_voice_profile()
        drv_name = str(driver_name or getattr(ui_cfg, "driver_name", "Driver") or "Driver").strip() or "Driver"
        speed = float(speaking_speed or getattr(ui_cfg, "speaking_speed", 1.05) or 1.05)
        greeting_text = (
            f"Cek radio, {drv_name}. {profile.display_name} di pit wall, telemetri tersinkron, siap memandu."
            if profile.language == "id"
            else f"Radio check, {drv_name}. {profile.display_name} here on the pit wall, telemetry synced, standing by."
        )

        def _is_cancelled() -> bool:
            if gen != self._greeting_generation:
                return True
            if self.current_state in ("DRIVER_SPEAKING", "PROCESSING", "ENGINEER_SPEAKING"):
                return True
            if getattr(globals().get("global_ptt_listener"), "_handling_bg_ptt", False):
                return True
            return False

        if _is_cancelled():
            return {
                "ok": True,
                "cancelled": True,
                "role": "engineer",
                "sender": profile.display_name,
                "engine": profile.engine,
                "voice_id": profile.voice_id,
                "text": "",
                "timestamp": time.strftime("%H:%M:%S"),
                "source": "greeting",
                "audio_base64": None,
            }

        logger.info(
            "[RADIO-DISPATCH] source=greeting engine=%s voice_id=%s speaker=%s",
            profile.engine,
            profile.voice_id,
            profile.display_name,
        )

        audio_b64 = None
        pcm_audio = None
        pcm_sr = int(getattr(self.config.audio, "playback_sample_rate", 24000) or 24000)
        if generate_audio and float(getattr(self.config.audio, "radio_volume", 1.35)) > 0.0:
            try:
                pcm_audio, pcm_sr, audio_b64 = await self.synthesize_processed_radio(
                    greeting_text,
                    profile.voice_id,
                    speaking_speed=speed,
                    include_squelch=True,
                    include_base64=(not play_backend),
                )
            except Exception:
                logger.exception("[RADIO-DISPATCH] Startup greeting TTS synthesis failed")
                pcm_audio = None
                audio_b64 = None

        if _is_cancelled():
            logger.info("[RADIO-DISPATCH] Dropped cancelled startup greeting post-synthesis")
            return {
                "ok": True,
                "cancelled": True,
                "role": "engineer",
                "sender": profile.display_name,
                "engine": profile.engine,
                "voice_id": profile.voice_id,
                "text": "",
                "timestamp": time.strftime("%H:%M:%S"),
                "source": "greeting",
                "audio_base64": None,
            }

        msg_id = self._next_radio_msg_id()
        ts_str = time.strftime("%H:%M:%S")
        entry = self._record_history(
            role="engineer",
            sender=profile.display_name,
            text=greeting_text,
            source="greeting",
            engine=profile.engine,
            voice_id=profile.voice_id,
            timestamp=ts_str,
            msg_id=msg_id,
        )
        self.latest_radio_text = greeting_text
        self.latest_engineer_name = profile.display_name
        self.speaking_until_ts = time.time() + max(2.0, min(8.0, len(greeting_text) * 0.065))

        await self.broadcast({
            "type": "engineer_reply",
            **(entry or {}),
            "engineer_name": profile.display_name,
            "driver_name": drv_name,
            "_skip_history_record": True,
        })

        if play_backend and pcm_audio is not None and len(pcm_audio) > 0:
            self.audio_queue.enqueue(
                pcm_audio,
                pcm_sr,
                channel="greeting",
                text=greeting_text,
                priority=1,
            )

        return {
            "ok": True,
            "cancelled": False,
            **(entry or {}),
            "audio_base64": audio_b64,
        }

    async def synthesize_processed_radio(
        self,
        text: str,
        voice: Optional[str] = None,
        speaking_speed: float = 1.05,
        include_squelch: bool = True,
        *,
        normalize_speech: bool = True,
        language: Optional[str] = None,
        engine_pref: Optional[str] = None,
        local_voice: Optional[str] = None,
        include_base64: bool = True,
    ) -> Tuple[Optional[object], int, Optional[str]]:
        """
        Synthesizes speech via DualTTSEngine (Cloud streaming Edge-TTS or Local Kokoro INT8),
        applies spoken-number radio normalization + vocal EQ + RMS normalization + limiter + squelch,
        and returns `(float32_pcm, sample_rate, wav_data_uri)`.
        """
        sr = int(getattr(self.config.audio, "playback_sample_rate", 24000) or 24000)
        lang, pref, cloud_voice, loc_voice = self._resolve_voices_and_engine(
            language=language,
            voice=voice,
            engine_pref=engine_pref,
            local_voice=local_voice,
        )
        spoken = normalize_for_speech(text, language=lang) if normalize_speech else str(text or "").strip()
        if not spoken:
            return None, sr, None

        pcm, src_sr, _used_engine = await self.tts.synthesize_to_pcm(
            spoken,
            engine_pref=pref,
            cloud_voice=cloud_voice,
            local_voice=loc_voice,
            language=lang,
            speaking_speed=speaking_speed,
        )
        if pcm is None or len(pcm) == 0:
            return None, sr, None

        radio_vol = float(getattr(self.config.audio, "radio_volume", 1.35))
        beep_vol = float(getattr(self.config.audio, "beep_volume", 1.0))
        tail_pcm = None
        if include_squelch and getattr(self.config.dsp, "mic_clicks_enabled", True) and radio_vol > 0.0:
            tail_pcm = self.squelch.generate_ptt_close_beep(
                sample_rate=sr,
                beep_volume=min(1.0, beep_vol * 0.75),
                radio_volume=radio_vol,
            )

        pcm_out, out_sr, wav_b64 = await asyncio.to_thread(
            process_tts_pcm_samples,
            pcm,
            self.dsp,
            src_sr,
            sr,
            radio_vol,
            bool(getattr(self.config.dsp, "enabled", True)),
            tail_pcm,
            include_base64,
        )
        return pcm_out, out_sr, (wav_b64 or None)

    async def process_and_stream_ptt_query(
        self,
        query: str,
        language: str = "en",
        driver_name: str = "Driver",
        engineer_name: str = "Alex",
        voice: Optional[str] = None,
        speaking_speed: float = 1.05,
    ) -> dict:
        """
        Low-latency streaming PTT pipeline:
        Routes Fast-Path in 0ms or streams Groq `llama-3.1-8b-instant` sentences, normalizing numbers
        for speech and streaming each sentence chunk directly into `RadioAudioQueue` as it finishes.
        """
        snap = telemetry_hub.latest_snapshot
        self.cancel_pending_greeting("ptt_stream_query")
        if language:
            self.config.app.language = language

        profile = self.get_active_voice_profile()
        lang = profile.language
        pref = profile.engine
        cloud_voice = (
            profile.voice_id
            if profile.engine == "cloud"
            else (self.config.ai.tts_voice_en or "en-GB-RyanNeural")
        )
        loc_voice = (
            profile.voice_id
            if profile.engine == "local"
            else normalize_local_kokoro_voice(getattr(self.config.ai, "tts_voice_local", "bm_george"))
        )
        eng_name = profile.display_name
        logger.info(
            "[RADIO-DISPATCH] source=ptt engine=%s voice_id=%s speaker=%s",
            profile.engine,
            profile.voice_id,
            eng_name,
        )
        sr = int(getattr(self.config.audio, "playback_sample_rate", 24000) or 24000)
        radio_vol = float(getattr(self.config.audio, "radio_volume", 1.35))
        beep_vol = float(getattr(self.config.audio, "beep_volume", 1.0))
        dsp_enabled = bool(getattr(self.config.dsp, "enabled", True))
        loop = asyncio.get_running_loop()

        full_parts: List[str] = []
        last_stats: dict = {}
        is_fast_route = True
        play_events: List[asyncio.Event] = []
        started_speaking = [False]

        async for sent_text, is_final, meta in self.engineer.stream_query_sentences(
            query,
            snap,
            engineer_name=eng_name,
            driver_name=driver_name,
            spotter_last_active_ts=self._last_spotter_active_ts,
        ):
            is_fast_route = bool(meta.get("is_fast", is_fast_route))
            last_stats = meta
            if meta.get("offline"):
                await self.broadcast({
                    "type": "radio_status",
                    "offline": True,
                    "message": OFFLINE_RADIO_MESSAGE,
                })
                return {"reply": OFFLINE_RADIO_MESSAGE, "is_fast": False, "stats": meta}

            if sent_text:
                full_parts.append(sent_text)

            spoken_chunk = meta.get("spoken_text") or (normalize_for_speech(sent_text, language=lang) if sent_text else "")
            if spoken_chunk and radio_vol > 0.0:
                tail_pcm = None
                if is_final and getattr(self.config.dsp, "mic_clicks_enabled", True):
                    tail_pcm = self.squelch.generate_ptt_close_beep(
                        sample_rate=sr,
                        beep_volume=min(1.0, beep_vol * 0.75),
                        radio_volume=radio_vol,
                    )
                try:
                    raw_pcm, src_sr, _used = await self.tts.synthesize_to_pcm(
                        spoken_chunk,
                        engine_pref=pref,
                        cloud_voice=cloud_voice,
                        local_voice=loc_voice,
                        language=lang,
                        speaking_speed=speaking_speed,
                    )
                    if raw_pcm is not None and len(raw_pcm) > 0:
                        proc_pcm, out_sr, _b64 = await asyncio.to_thread(
                            process_tts_pcm_samples,
                            raw_pcm,
                            self.dsp,
                            src_sr,
                            sr,
                            radio_vol,
                            dsp_enabled,
                            tail_pcm,
                            False,
                        )
                        if len(proc_pcm) > 0:
                            done_evt = asyncio.Event()
                            play_events.append(done_evt)

                            def _on_chunk_start():
                                if not started_speaking[0]:
                                    started_speaking[0] = True
                                    if not loop.is_closed():
                                        asyncio.run_coroutine_threadsafe(
                                            self.broadcast({"type": "ptt_state", "state": "ENGINEER_SPEAKING"}),
                                            loop,
                                        )

                            def _on_chunk_done(_played: bool, _evt=done_evt):
                                if not loop.is_closed():
                                    loop.call_soon_threadsafe(_evt.set)

                            self.audio_queue.enqueue(
                                proc_pcm,
                                out_sr,
                                channel="engineer",
                                text=sent_text or spoken_chunk,
                                priority=1,
                                on_start=_on_chunk_start,
                                on_complete=_on_chunk_done,
                            )
                except Exception:
                    logger.exception("[RADIO] Sentence TTS chunk failed")

        reply_text = str(last_stats.get("full_reply") or " ".join(full_parts)).strip()
        if reply_text:
            await self.broadcast({
                "type": "engineer_reply",
                "id": self._next_radio_msg_id(),
                "driver_id": self._next_radio_msg_id(),
                "role": "engineer",
                "sender": eng_name,
                "engine": profile.engine,
                "voice_id": profile.voice_id,
                "timestamp": time.strftime("%H:%M:%S"),
                "source": "ptt_engineer",
                "user_text": query.strip(),
                "text": reply_text,
                "engineer_name": eng_name,
                "driver_name": str(driver_name or "Driver"),
            })

        for evt in play_events:
            await evt.wait()

        return {"reply": reply_text, "is_fast": is_fast_route, "stats": last_stats}

    async def process_query(
        self,
        query: str,
        language: str = "en",
        driver_name: str = "Driver",
        engineer_name: str = "Alex",
        voice: Optional[str] = None,
        speaking_speed: float = 1.05,
        generate_audio: bool = True,
        client_turn_id: Optional[str] = None,
        _return_pcm: bool = False,
    ) -> dict:
        snap = telemetry_hub.latest_snapshot
        self.cancel_pending_greeting("ptt_query")
        if language:
            self.config.app.language = language
        profile = self.get_active_voice_profile()
        eng_name = profile.display_name
        drv_name = str(driver_name or getattr(getattr(self.config, "ui", None), "driver_name", "Driver") or "Driver")
        logger.info(
            "[RADIO-DISPATCH] source=ptt engine=%s voice_id=%s speaker=%s",
            profile.engine,
            profile.voice_id,
            eng_name,
        )
        reply_text, is_fast, stats = self.engineer.process_query(
            query,
            snap,
            engineer_name=eng_name,
            driver_name=drv_name,
            spotter_last_active_ts=self._last_spotter_active_ts,
        )
        ts_str = time.strftime("%H:%M:%S")
        drv_entry = None
        eng_entry = None
        drv_msg_id = f"{client_turn_id}_drv" if client_turn_id else self._next_radio_msg_id()
        eng_msg_id = f"{client_turn_id}_eng" if client_turn_id else self._next_radio_msg_id()
        if reply_text:
            self.latest_radio_text = str(reply_text)
            self.latest_engineer_name = eng_name
            self.speaking_until_ts = time.time() + max(2.0, min(8.0, len(self.latest_radio_text) * 0.065))
            drv_entry = self._record_history(
                role="driver",
                sender=drv_name,
                text=str(query),
                source="ptt_user",
                timestamp=ts_str,
                msg_id=drv_msg_id,
            )
            eng_entry = self._record_history(
                role="engineer",
                sender=eng_name,
                text=self.latest_radio_text,
                source="ptt_engineer",
                engine=profile.engine,
                voice_id=profile.voice_id,
                timestamp=ts_str,
                msg_id=eng_msg_id,
            )
            if getattr(self, "proactive_watcher", None) is not None:
                self.proactive_watcher.notify_ptt_completed(
                    completed_laps=getattr(snap, "completed_laps", None)
                )

        audio_base64 = None
        pcm_audio = None
        pcm_sample_rate = int(getattr(self.config.audio, "playback_sample_rate", 24000) or 24000)
        if generate_audio and reply_text and not (isinstance(stats, dict) and stats.get("offline")):
            try:
                pcm_audio, pcm_sample_rate, audio_base64 = await self.synthesize_processed_radio(
                    reply_text,
                    profile.voice_id,
                    speaking_speed=speaking_speed,
                    include_squelch=True,
                )
            except Exception:
                audio_base64 = None
                pcm_audio = None

        if not _return_pcm and audio_base64:
            await asyncio.to_thread(self.audio_queue.wait_for_spotter_idle, 4.0)

        if eng_entry is not None and not _return_pcm:
            if drv_entry is not None:
                await self.broadcast({
                    "type": "radio_message",
                    **drv_entry,
                    "driver_name": drv_name,
                    "engineer_name": eng_name,
                    "_skip_history_record": True,
                })
            await self.broadcast({
                "type": "engineer_reply",
                **eng_entry,
                "engineer_name": eng_name,
                "driver_name": drv_name,
                "_skip_history_record": True,
                "_skip_user_record": True,
            })

        result = {
            **(eng_entry or {}),
            "reply": reply_text,
            "is_fast": is_fast,
            "stats": stats,
            "audio_base64": audio_base64,
            "driver_message": drv_entry,
        }
        if _return_pcm:
            result["pcm_audio"] = pcm_audio
            result["pcm_sample_rate"] = pcm_sample_rate
        return result


def get_tracks_dir() -> Path:
    """Returns persistent directory for learned 2D circuit JSON files."""
    return resolve_tracks_dir()


_ACC_TRACK_ALIASES: Dict[str, str] = {
    "ricardo_tormo": "valencia",
    "circuit_ricardo_tormo": "valencia",
    "bathurst": "mount_panorama",
    "circuit_of_the_americas": "cota",
    "austin": "cota",
    "nordschleife": "nurburgring_24h",
    "nurb_24h": "nurburgring_24h",
    "nurburgring24h": "nurburgring_24h",
    "paulricard": "paul_ricard",
    "mountpanorama": "mount_panorama",
    "brandshatch": "brands_hatch",
    "lagunaseca": "laguna_seca",
    "oultonpark": "oulton_park",
    "redbullring": "red_bull_ring",
    "watkinsglen": "watkins_glen",
}


def _fit_rigid_2d_transform(
    src_pts: List[Tuple[float, float]],
    dst_pts: List[Tuple[float, float]],
) -> Optional[Tuple[bool, float, float, float, float, float, float]]:
    """
    Fits an orthogonal 2D rigid alignment (rotation +/- reflection + translation)
    mapping ACC world `(x, z)` into `normalized_spline` `[x, z]` coordinates.
    Returns `(reflect_x, cos_t, sin_t, sx_bar, sz_bar, dx_bar, dz_bar)` or None.
    """
    n = min(len(src_pts), len(dst_pts))
    if n < 10:
        return None
    s_xs = [p[0] for p in src_pts[:n]]
    s_zs = [p[1] for p in src_pts[:n]]
    spread = math.hypot(max(s_xs) - min(s_xs), max(s_zs) - min(s_zs))
    if spread < 80.0:
        return None

    sx_bar = sum(s_xs) / n
    sz_bar = sum(s_zs) / n
    dx_bar = sum(p[0] for p in dst_pts[:n]) / n
    dz_bar = sum(p[1] for p in dst_pts[:n]) / n

    best_cfg = None
    best_err = float("inf")
    for reflect_x in (False, True):
        a = 0.0
        b = 0.0
        for (sx, sz), (dx, dz) in zip(src_pts[:n], dst_pts[:n]):
            px = -(sx - sx_bar) if reflect_x else (sx - sx_bar)
            pz = sz - sz_bar
            qx = dx - dx_bar
            qz = dz - dz_bar
            a += px * qx + pz * qz
            b += px * qz - pz * qx
        if abs(a) < 1e-9 and abs(b) < 1e-9:
            continue
        theta = math.atan2(b, a)
        ct = math.cos(theta)
        st = math.sin(theta)
        sq_err = 0.0
        for (sx, sz), (dx, dz) in zip(src_pts[:n], dst_pts[:n]):
            px = -(sx - sx_bar) if reflect_x else (sx - sx_bar)
            pz = sz - sz_bar
            rx = ct * px - st * pz + dx_bar
            rz = st * px + ct * pz + dz_bar
            sq_err += (rx - dx) ** 2 + (rz - dz) ** 2
        rmse = math.sqrt(sq_err / n)
        if rmse < best_err:
            best_err = rmse
            best_cfg = (reflect_x, ct, st, sx_bar, sz_bar, dx_bar, dz_bar)

    if best_cfg is None or best_err > 30.0:
        return None
    return best_cfg


def _apply_rigid_2d(
    x: float,
    z: float,
    xform: Tuple[bool, float, float, float, float, float, float],
) -> Tuple[float, float]:
    reflect_x, ct, st, sx_bar, sz_bar, dx_bar, dz_bar = xform
    px = -(x - sx_bar) if reflect_x else (x - sx_bar)
    pz = z - sz_bar
    rx = ct * px - st * pz + dx_bar
    rz = st * px + ct * pz + dz_bar
    return round(rx, 2), round(rz, 2)


class TrackSplineRecorder:
    """
    Self-learning 2D track outline manager with pre-bundled `normalized_spline` lookup
    and silent background upgrade to native `acc_world` `(X, Z)` coordinates on lap completion.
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
        self._saved_coord_spaces: Dict[str, str] = {}
        self._saved_names: Dict[str, str] = {}
        self._current_track_id: str = ""
        self._recording_points: List[List[float]] = []
        self._calib_samples: List[Tuple[float, float, float]] = []
        self._calib_transform: Optional[Tuple[bool, float, float, float, float, float, float]] = None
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
        while "__" in cleaned:
            cleaned = cleaned.replace("__", "_")
        return cleaned

    @classmethod
    def resolve_canonical_track_id(cls, track_id: str) -> str:
        safe_id = cls.sanitize_track_id(track_id)
        if not safe_id:
            return ""
        if safe_id in _ACC_TRACK_ALIASES:
            return _ACC_TRACK_ALIASES[safe_id]
        stripped = re.sub(r"_20\d{2}$", "", safe_id)
        if stripped in _ACC_TRACK_ALIASES:
            return _ACC_TRACK_ALIASES[stripped]
        return stripped or safe_id

    def _track_file(self, safe_id: str) -> Path:
        return self.tracks_dir / f"{safe_id}.json"

    def _find_existing_track_file(self, safe_id: str) -> Tuple[str, Optional[Path]]:
        if not safe_id:
            return safe_id, None
        candidates = [safe_id]
        canon = self.resolve_canonical_track_id(safe_id)
        if canon and canon not in candidates:
            candidates.append(canon)
        for cand in candidates:
            p = self._track_file(cand)
            if p.exists():
                return cand, p
        return canon or safe_id, None

    def get_saved_outline(self, track_id: str) -> List[List[float]]:
        safe_id = self.sanitize_track_id(track_id)
        if not safe_id or safe_id in ("not_connected", "acc_menu", "acc"):
            return []
        canon_id, path = self._find_existing_track_file(safe_id)
        with self._lock:
            for key in (safe_id, canon_id):
                if key in self._saved_outlines:
                    return self._saved_outlines[key]

        if path is not None and path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                pts = raw.get("points", []) if isinstance(raw, dict) else raw
                coord_space = (
                    str(raw.get("coord_space") or "acc_world")
                    if isinstance(raw, dict)
                    else "acc_world"
                )
                track_name = str(raw.get("name") or "") if isinstance(raw, dict) else ""
                if isinstance(pts, list) and pts:
                    norm_pts = [
                        [float(p[0]), float(p[1])]
                        for p in pts
                        if isinstance(p, (list, tuple)) and len(p) >= 2
                    ]
                    if norm_pts:
                        with self._lock:
                            self._saved_outlines[canon_id] = norm_pts
                            self._saved_coord_spaces[canon_id] = coord_space
                            if track_name:
                                self._saved_names[canon_id] = track_name
                        return norm_pts
            except Exception:
                pass
        return []

    def get_saved_coord_space(self, track_id: str) -> str:
        safe_id = self.sanitize_track_id(track_id)
        if not safe_id or safe_id in ("not_connected", "acc_menu", "acc"):
            return ""
        self.get_saved_outline(safe_id)
        canon_id = self.resolve_canonical_track_id(safe_id)
        with self._lock:
            return self._saved_coord_spaces.get(safe_id) or self._saved_coord_spaces.get(canon_id, "")

    def _save_outline(
        self,
        safe_id: str,
        points: List[List[float]],
        coord_space: str = "acc_world",
        name: str = "",
    ) -> None:
        self.tracks_dir.mkdir(parents=True, exist_ok=True)
        existing_name = name or self._saved_names.get(safe_id) or safe_id
        payload = {
            "track_id": safe_id,
            "name": existing_name,
            "coord_space": coord_space,
            "point_count": len(points),
            "start_finish": list(points[0]) if points else [0.0, 0.0],
            "points": points,
        }
        atomic_write_text(self._track_file(safe_id), json.dumps(payload), encoding="utf-8")
        with self._lock:
            self._saved_outlines[safe_id] = points
            self._saved_coord_spaces[safe_id] = coord_space
            if existing_name:
                self._saved_names[safe_id] = existing_name

    def reset_recording(self) -> None:
        with self._lock:
            self._current_track_id = ""
            self._recording_points = []
            self._calib_samples = []
            self._calib_transform = None
            self._last_sample_pos = None
            self._last_completed_laps = None

    def get_calib_transform(self, track_id: str) -> Optional[Tuple[bool, float, float, float, float, float, float]]:
        canon_id, _ = self._find_existing_track_file(self.sanitize_track_id(track_id))
        with self._lock:
            if canon_id == self._current_track_id or self.sanitize_track_id(track_id) == self._current_track_id:
                return self._calib_transform
        return None

    def update(self, snap: TelemetrySnapshot) -> None:
        raw_id = getattr(snap, "track_id", "") or snap.track
        safe_id = self.sanitize_track_id(raw_id)
        if not snap.is_live or not safe_id or safe_id in ("not_connected", "acc_menu", "acc"):
            return

        canon_id, _ = self._find_existing_track_file(safe_id)
        save_key = canon_id or safe_id
        saved_pts = self.get_saved_outline(save_key)
        coord_space = self.get_saved_coord_space(save_key)

        # Fully calibrated native ACC world coordinates: no background recording needed
        if saved_pts and coord_space == "acc_world":
            with self._lock:
                if save_key != self._current_track_id:
                    self._current_track_id = save_key
                    self._recording_points = []
                    self._calib_samples = []
                    self._calib_transform = None
                    self._last_sample_pos = None
                self._last_completed_laps = snap.completed_laps
            return

        # Never let synthetic mock telemetry overwrite pre-bundled real circuit files
        if getattr(snap, "is_mock", False) and saved_pts:
            with self._lock:
                if save_key != self._current_track_id:
                    self._current_track_id = save_key
                self._last_completed_laps = snap.completed_laps
            return

        player_car = next((c for c in getattr(snap, "cars", []) if c.get("is_player")), None)
        if player_car is None:
            return
        px = float(player_car.get("x", 0.0))
        pz = float(player_car.get("z", 0.0))
        pnorm = float(player_car.get("normalized_pos") if player_car.get("normalized_pos") is not None else getattr(snap, "normalized_car_position", 0.0))

        points_to_save: Optional[List[List[float]]] = None
        new_calib: Optional[Tuple[bool, float, float, float, float, float, float]] = None
        with self._lock:
            if save_key != self._current_track_id:
                self._current_track_id = save_key
                self._recording_points = []
                self._calib_samples = []
                self._calib_transform = None
                self._last_sample_pos = None
                self._last_completed_laps = None

            if self._last_sample_pos is None:
                self._recording_points.append([round(px, 2), round(pz, 2)])
                self._last_sample_pos = (px, pz)
                if saved_pts and 0.0 <= pnorm <= 1.0:
                    self._calib_samples.append((px, pz, pnorm))
            else:
                dist = math.hypot(px - self._last_sample_pos[0], pz - self._last_sample_pos[1])
                if dist >= self.sample_distance_m and len(self._recording_points) < 6000:
                    self._recording_points.append([round(px, 2), round(pz, 2)])
                    self._last_sample_pos = (px, pz)
                    if saved_pts and 0.0 <= pnorm <= 1.0 and len(self._calib_samples) < 250:
                        self._calib_samples.append((px, pz, pnorm))
                        if len(self._calib_samples) >= 10 and (
                            self._calib_transform is None or len(self._calib_samples) % 5 == 0
                        ):
                            src = [(a, b) for a, b, _ in self._calib_samples]
                            dst = [
                                tuple(_interpolate_closed_polyline(saved_pts, np_v))
                                for _, _, np_v in self._calib_samples
                            ]
                            new_calib = _fit_rigid_2d_transform(src, dst)
                            if new_calib is not None:
                                self._calib_transform = new_calib

            if self._last_completed_laps is not None and snap.completed_laps > self._last_completed_laps:
                already_native = (coord_space == "acc_world")
                if not already_native and len(self._recording_points) >= 3:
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
                        self._calib_samples = []
                        self._calib_transform = None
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
                saved_name = self._saved_names.get(save_key) or snap.track or save_key
                self._save_outline(save_key, points_to_save, coord_space="acc_world", name=saved_name)
            except Exception:
                pass

    def get_outline_payload(self, track_id: str) -> dict:
        safe_id = self.sanitize_track_id(track_id)
        canon_id, _ = self._find_existing_track_file(safe_id)
        key = canon_id or safe_id
        saved = self.get_saved_outline(key)
        coord_space = self.get_saved_coord_space(key) if saved else ""
        with self._lock:
            live = list(self._recording_points) if key and key == self._current_track_id else []
            t_name = self._saved_names.get(key, "")
        is_mapped = bool(saved)
        return {
            "track_outline": saved if is_mapped else live,
            "track_outline_live": live,
            "track_outline_saved": is_mapped,
            "is_track_mapped": is_mapped,
            "coord_space": coord_space,
            "track_name": t_name,
        }


def _interpolate_closed_polyline(points: List[List[float]], frac: float) -> List[float]:
    """Interpolates `[x, z]` along a closed 2D polyline at normalized arc fraction `[0.0, 1.0)`."""
    if not points:
        return [0.0, 0.0]
    if len(points) == 1:
        return [round(float(points[0][0]), 2), round(float(points[0][1]), 2)]
    pts = [list(p) for p in points]
    if math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) > 1.0:
        pts.append(list(pts[0]))
    cum = [0.0]
    for i in range(1, len(pts)):
        cum.append(cum[-1] + math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]))
    total = cum[-1]
    if total <= 1e-6:
        return [round(float(pts[0][0]), 2), round(float(pts[0][1]), 2)]
    target = (float(frac) % 1.0) * total
    idx = max(0, min(len(pts) - 2, bisect.bisect_right(cum, target) - 1))
    seg_len = cum[idx + 1] - cum[idx]
    t = (target - cum[idx]) / max(1e-9, seg_len)
    x = pts[idx][0] + t * (pts[idx + 1][0] - pts[idx][0])
    z = pts[idx][1] + t * (pts[idx + 1][1] - pts[idx][1])
    return [round(x, 2), round(z, 2)]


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
        coord_space: str = "acc_world",
        calib_transform: Optional[Tuple[bool, float, float, float, float, float, float]] = None,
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
                is_player = bool(c.get("is_player"))
                given_norm = c.get("normalized_pos")

                if coord_space == "normalized_spline":
                    if given_norm is not None:
                        prog = round(float(given_norm) % 1.0, 4)
                        mx, mz = _interpolate_closed_polyline(outline_points, prog)
                        c["x"] = mx
                        c["z"] = mz
                        cx, cz = float(mx), float(mz)
                        lateral_dist = 0.0
                    elif calib_transform is not None and c.get("x") is not None and c.get("z") is not None:
                        cx, cz = _apply_rigid_2d(float(c["x"]), float(c["z"]), calib_transform)
                        c["x"] = cx
                        c["z"] = cz
                        prog, lateral_dist = self.project_point_with_distance(cx, cz, outline_points)
                    else:
                        # Uncalibrated opponent without UDP spline before 2D rigid alignment converges:
                        # keep Standings entry cleanly while hiding raw ACC-world point from normalized map bbox.
                        c["x"] = None
                        c["z"] = None
                        if "race_number" not in c:
                            c["race_number"] = None
                        c["is_in_pit"] = bool(c.get("is_in_pit", False))
                        fallback_score = (
                            1000.0 - float(c["position"])
                            if c.get("position")
                            else float(player_completed_laps) - 1.0
                        )
                        scores.append((fallback_score, idx, c))
                        continue
                else:
                    cx = float(c.get("x", 0.0))
                    cz = float(c.get("z", 0.0))
                    prog, lateral_dist = self.project_point_with_distance(cx, cz, outline_points)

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
        self.active_connections: Dict[WebSocket, asyncio.AbstractEventLoop] = {}
        self.track_recorder: TrackSplineRecorder = TrackSplineRecorder()
        self.leaderboard_tracker: SplineLeaderboardTracker = SplineLeaderboardTracker()
        self.session_recorder: SessionRecorder = SessionRecorder()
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
        try:
            self.session_recorder.flush_session()
        except Exception:
            pass
        self.session_recorder = SessionRecorder(output_dir=self.session_recorder.output_dir)
        self.provider = provider
        self.track_recorder.reset_recording()
        self.leaderboard_tracker.reset()
        hub = globals().get("radio_hub")
        if hub is not None and getattr(hub, "spotter_engine", None) is not None:
            hub.spotter_engine.reset()
        if hub is not None and getattr(hub, "proactive_watcher", None) is not None:
            hub.proactive_watcher.reset_periodic_state()
        self.latest_snapshot = self.provider.get_snapshot()
        self.track_recorder.update(self.latest_snapshot)

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections[websocket] = asyncio.get_running_loop()
        # Immediately send the latest snapshot upon connection
        await websocket.send_json(self.serialize_snapshot(self.latest_snapshot))

    def disconnect(self, websocket: WebSocket):
        self.active_connections.pop(websocket, None)

    def serialize_snapshot(self, snap: TelemetrySnapshot) -> dict:
        track_id = getattr(snap, "track_id", "") or TrackSplineRecorder.sanitize_track_id(snap.track)
        outline_info = self.track_recorder.get_outline_payload(track_id)
        coord_space = outline_info.get("coord_space", "")
        calib_xform = (
            self.track_recorder.get_calib_transform(track_id)
            if coord_space == "normalized_spline"
            else None
        )
        enriched_cars = self.leaderboard_tracker.enrich_cars(
            track_id=track_id,
            outline_points=outline_info["track_outline"],
            cars=list(getattr(snap, "cars", []) or []),
            player_completed_laps=int(snap.completed_laps),
            player_fallback_pos=int(snap.position),
            use_spline_ranking=bool(outline_info["track_outline_saved"]),
            flag=int(snap.flag),
            snapshot_ts=float(snap.timestamp),
            coord_space=coord_space,
            calib_transform=calib_xform,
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
            "current_lap_time": getattr(snap, "current_lap_time", "--:--.---"),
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
            "session_time_left_s": round(float(getattr(snap, "session_time_left_s", 0.0) or 0.0), 1),
            "tc_level": int(getattr(snap, "tc_level", 0) or 0),
            "abs_level": int(getattr(snap, "abs_level", 0) or 0),
            "pit_limiter": bool(getattr(snap, "pit_limiter", False)),
            "last_sector_time_ms": int(getattr(snap, "last_sector_time_ms", 0) or 0),
            "current_sector_index": int(getattr(snap, "current_sector_index", 0) or 0),
            "session_top_speed_kmh": round(max(float(getattr(self.session_recorder, "_max_speed_kmh", 0.0) or 0.0), float(snap.speed_kmh or 0.0) if snap.is_live else 0.0), 1),
            "cars": enriched_cars,
            "track_outline": outline_info["track_outline"],
            "track_outline_live": outline_info["track_outline_live"],
            "track_outline_saved": outline_info["track_outline_saved"],
            "is_track_mapped": outline_info["is_track_mapped"],
            "coord_space": coord_space,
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
                saved_session_path = self.session_recorder.observe_snapshot(snap)

                hub = globals().get("radio_hub")
                spotter_callout = None
                try:
                    if hub is not None and getattr(hub, "spotter_engine", None) is not None:
                        spotter_callout = hub.spotter_engine.evaluate(snap, self.config)
                        if spotter_callout is not None:
                            asyncio.create_task(hub.enqueue_spotter_callout(spotter_callout))
                except Exception:
                    logger.exception("[SPOTTER] broadcast_loop evaluate failed")

                try:
                    if (
                        hub is not None
                        and getattr(hub, "proactive_watcher", None) is not None
                        and not getattr(hub, "_periodic_update_in_flight", False)
                    ):
                        spotter_state = str(getattr(hub.spotter_engine, "confirmed_state", "CLEAR") or "CLEAR").upper()
                        spotter_active = (
                            spotter_callout is not None
                            or hub.audio_queue.current_channel == "spotter"
                            or spotter_state != "CLEAR"
                        )
                        ptt_active = (
                            hub.current_state in ("DRIVER_SPEAKING", "PROCESSING", "ENGINEER_SPEAKING")
                            or hub.audio_queue.current_channel == "engineer"
                            or bool(getattr(global_ptt_listener, "_handling_bg_ptt", False))
                        )
                        lang = str(getattr(self.config.app, "language", "en") or "en")
                        periodic_alert = hub.proactive_watcher.evaluate_periodic_update(
                            snap,
                            language=lang,
                            is_spotter_active=spotter_active,
                            is_ptt_active=ptt_active,
                        )
                        if periodic_alert is not None:
                            asyncio.create_task(hub.enqueue_periodic_update(periodic_alert))
                except Exception:
                    logger.exception("[PROACTIVE] broadcast_loop watcher evaluation failed")

                # Update circuit trace data point
                # If provider is mock or live, use real throttle & brake inputs
                thr_raw = getattr(snap, "throttle_input", None)
                if thr_raw is not None:
                    throttle = float(thr_raw)
                else:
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
                    await _send_to_connections(self.active_connections, payload)

                    if saved_session_path is not None and saved_session_path.exists():
                        try:
                            session_json = json.loads(saved_session_path.read_text(encoding="utf-8"))
                            await _send_to_connections(self.active_connections, {
                                "type": "session_saved",
                                "filename": saved_session_path.name,
                                "session_data": session_json,
                            })
                        except Exception:
                            pass

            except Exception:
                # Keep loop alive even on transient read errors
                logger.exception("[TELEMETRY] broadcast_loop iteration error")

            await asyncio.sleep(self.poll_interval)

    def start(self):
        if not self.is_running:
            self.is_running = True
            loop = asyncio.get_event_loop()
            self._task = loop.create_task(self.broadcast_loop())

    def stop(self):
        self.is_running = False
        try:
            self.session_recorder.flush_session()
        except Exception:
            pass
        if self._task and not self._task.done():
            self._task.cancel()


def _config_to_ptt_binding(cfg: AppConfig) -> dict:
    """Builds frontend/listener ptt_binding dictionary from InputConfig."""
    inp = getattr(cfg, "input", None)
    if inp is None:
        return {"type": "keyboard", "code": "Space", "label": "Space (Default)"}
    b_code = str(getattr(inp, "binding_code", "") or "").strip()
    b_label = str(getattr(inp, "binding_label", "") or "").strip()
    if b_code:
        return {
            "type": "keyboard",
            "code": b_code,
            "label": b_label or f"Keyboard ({b_code})",
        }
    kb_key = str(getattr(inp, "keyboard_ptt_key", "") or "").strip()
    if getattr(inp, "ptt_button_index", 0) > 0 or (
        b_label and ("Wheel" in b_label or "Gamepad" in b_label or "Button" in b_label)
    ):
        dev_i = int(getattr(inp, "device_index", 0) or 0)
        btn_i = int(getattr(inp, "ptt_button_index", 0) or 0)
        return {
            "type": "gamepad",
            "deviceIndex": dev_i,
            "buttonIndex": btn_i,
            "label": b_label or f"Wheel/Gamepad Button {btn_i}",
        }
    key_code = "Space" if kb_key.lower() in ("", "space") else kb_key
    return {
        "type": "keyboard",
        "code": key_code,
        "label": b_label or ("Space (Default)" if key_code == "Space" else f"Keyboard ({key_code})"),
    }


def _apply_ptt_binding_to_config(cfg: AppConfig, binding: dict, listener=None) -> None:
    """Applies frontend ptt_binding dict onto cfg.input fields cleanly."""
    if not isinstance(binding, dict) or not binding.get("type"):
        return
    inp = cfg.input
    b_type = str(binding.get("type") or "keyboard").lower()
    label = str(binding.get("label") or "").strip()
    if b_type == "gamepad":
        dev_idx = int(binding.get("deviceIndex", inp.device_index) or 0)
        btn_idx = int(binding.get("buttonIndex", inp.ptt_button_index) or 0)
        inp.device_index = dev_idx
        inp.ptt_button_index = btn_idx
        inp.binding_code = ""
        inp.binding_label = label or f"Wheel/Gamepad Button {btn_idx}"
    else:
        code = str(binding.get("code") or "Space").strip() or "Space"
        inp.binding_code = code
        inp.binding_label = label or ("Space (Default)" if code == "Space" else code)
        inp.keyboard_fallback_enabled = True
        inp.keyboard_ptt_key = code[3:].lower() if (code.startswith("Key") and len(code) == 4) else code.lower()
        if listener is not None and hasattr(listener, "_resolve_win32_vk"):
            vk = listener._resolve_win32_vk(code)
            if vk is not None:
                inp.keyboard_fallback_vk = int(vk)


def _resolve_mic_device_index(device_name: Optional[str]) -> Optional[int]:
    """Resolves sounddevice input device index by name; returns None for System default."""
    return resolve_input_device_index(device_name)


def _resolve_active_profile_voice(cfg: AppConfig) -> str:
    """Returns the active TTS voice ID for `GlobalPttListener` via single source of truth."""
    hub = globals().get("radio_hub")
    local_tts = getattr(getattr(hub, "tts", None), "local", None) if hub is not None else None
    return get_active_voice_profile(cfg, local_tts=local_tts).voice_id


# Global telemetry, radio, and background PTT hubs
telemetry_hub = TelemetryHub()
radio_hub = RadioHub(config=telemetry_hub.config)
_startup_profile = radio_hub.get_active_voice_profile()
global_ptt_listener = GlobalPttListener(radio_hub)
global_ptt_listener.binding = _config_to_ptt_binding(telemetry_hub.config)
global_ptt_listener.profile.update({
    "driver_name": telemetry_hub.config.ui.driver_name,
    "engineer_name": _startup_profile.display_name,
    "voice": _startup_profile.voice_id,
    "speaking_speed": float(telemetry_hub.config.ui.speaking_speed),
    "language": _startup_profile.language,
    "volume": max(0.0, min(1.0, float(telemetry_hub.config.ui.radio_volume) / 100.0)),
})

FIREWALL_RULE_NAME = "RaceEngAI Phone Companion"
LEGACY_FIREWALL_RULE_NAME = "PitVoice Phone Companion"


def _is_valid_lan_ip(ip_str: str) -> bool:
    try:
        addr = ipaddress.IPv4Address(ip_str)
    except ValueError:
        return False
    return not (addr.is_loopback or addr.is_link_local or addr.is_unspecified or addr.is_multicast)


def get_lan_ipv4_addresses() -> Tuple[Optional[str], List[str]]:
    """
    Discovers the active LAN primary IPv4 address (via non-sending UDP probe to 8.8.8.8:80)
    and any additional non-loopback / non-169.254.x.x local IPv4 adapters as fallbacks.
    """
    primary: Optional[str] = None
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.settimeout(0.25)
            s.connect(("8.8.8.8", 80))
            cand = s.getsockname()[0]
            if _is_valid_lan_ip(cand):
                primary = cand
    except Exception:
        pass

    discovered: List[str] = []
    seen: Set[str] = set()
    for host_arg in (socket.gethostname(), ""):
        try:
            infos = socket.getaddrinfo(host_arg, None, socket.AF_INET)
            for info in infos:
                ip = info[4][0]
                if ip not in seen and _is_valid_lan_ip(ip):
                    seen.add(ip)
                    discovered.append(ip)
        except Exception:
            continue

    if primary is None and discovered:
        private_first = [ip for ip in discovered if ipaddress.IPv4Address(ip).is_private]
        primary = private_first[0] if private_first else discovered[0]

    if primary and primary not in seen:
        seen.add(primary)

    fallbacks = [ip for ip in discovered if ip != primary]
    return primary, fallbacks


def is_phone_firewall_allowed(port: int = 8765) -> bool:
    """Checks whether Windows Firewall inbound rule exists for the Phone Companion TCP port."""
    if os.name != "nt":
        return True
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    for rule_name in (FIREWALL_RULE_NAME, LEGACY_FIREWALL_RULE_NAME):
        try:
            proc = subprocess.run(
                ["netsh", "advfirewall", "firewall", "show", "rule", f"name={rule_name}"],
                capture_output=True,
                text=True,
                timeout=3,
                creationflags=flags,
            )
            if proc.returncode == 0 and str(int(port)) in (proc.stdout or ""):
                return True
        except Exception:
            continue
    return False


def allow_phone_firewall(port: int = 8765) -> dict:
    """Adds a Windows Firewall inbound rule via elevated netsh UAC prompt if missing."""
    port_i = int(port)
    if is_phone_firewall_allowed(port_i):
        return {"status": "ok", "firewall_allowed": True, "prompted": False}
    if os.name != "nt":
        return {"status": "ok", "firewall_allowed": True, "prompted": False}
    try:
        args = (
            f'advfirewall firewall add rule name="{FIREWALL_RULE_NAME}" '
            f'dir=in action=allow protocol=TCP localport={port_i}'
        )
        rc = ctypes.windll.shell32.ShellExecuteW(None, "runas", "netsh", args, None, 0)
        prompted = int(rc) > 32
        if prompted:
            time.sleep(0.5)
        allowed = is_phone_firewall_allowed(port_i)
        return {
            "status": "ok" if prompted else "error",
            "firewall_allowed": allowed,
            "prompted": prompted,
        }
    except Exception as exc:
        return {"status": "error", "firewall_allowed": False, "prompted": False, "message": str(exc)}


class PhoneCompanionServerManager:
    """Manages an optional secondary uvicorn server bound to 0.0.0.0:{port} for mobile companion devices."""

    def __init__(self, asgi_app: FastAPI, port: int = 8765) -> None:
        self.app = asgi_app
        self.port = int(port)
        self._server = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._last_error: Optional[str] = None

    def is_running(self) -> bool:
        with self._lock:
            return bool(self._thread is not None and self._thread.is_alive() and self._server is not None and not getattr(self._server, "should_exit", False))

    def start(self, port: Optional[int] = None) -> bool:
        if port is not None:
            self.port = int(port)
        with self._lock:
            if self._thread is not None and self._thread.is_alive() and self._server is not None and not getattr(self._server, "should_exit", False):
                return True
            self._last_error = None
            import uvicorn
            cfg = uvicorn.Config(
                self.app,
                host="0.0.0.0",
                port=self.port,
                lifespan="off",
                log_level="warning",
                log_config=None,
            )
            srv = uvicorn.Server(cfg)
            self._server = srv

            def _serve():
                try:
                    srv.run()
                except Exception as exc:
                    self._last_error = str(exc)

            t = threading.Thread(target=_serve, name=f"PhoneCompanion-{self.port}", daemon=True)
            self._thread = t
            t.start()

        deadline = time.time() + 2.0
        while time.time() < deadline:
            if getattr(srv, "started", False):
                return True
            if not t.is_alive():
                return False
            time.sleep(0.05)
        return t.is_alive()

    def stop(self) -> None:
        with self._lock:
            srv = self._server
            t = self._thread
            if srv is not None:
                srv.should_exit = True
        if t is not None and t.is_alive() and threading.current_thread() is not t:
            t.join(timeout=2.0)
        with self._lock:
            self._server = None
            self._thread = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    radio_hub.audio_queue.start()
    telemetry_hub.start()
    global_ptt_listener.start(asyncio.get_running_loop())
    if getattr(getattr(telemetry_hub.config, "phone_companion", None), "enabled", False):
        phone_manager.start()
    warm_task = None
    if getattr(getattr(telemetry_hub.config, "ui", None), "spotter_enabled", True) and not os.environ.get("PYTEST_CURRENT_TEST"):
        radio_hub.trigger_spotter_warmup_background(delay_s=0.35)
        warm_task = radio_hub._spotter_warm_task
    if normalize_tts_engine(getattr(telemetry_hub.config.ai, "tts_engine", "cloud")) == "local" and not os.environ.get("PYTEST_CURRENT_TEST"):
        prewarm_local_async(radio_hub.tts)
    yield
    # Shutdown
    if warm_task is not None and not warm_task.done():
        warm_task.cancel()
    phone_manager.stop()
    global_ptt_listener.stop()
    radio_hub.audio_queue.stop()
    radio_hub.player.stop()
    radio_hub.ducker.force_restore()
    telemetry_hub.stop()


app = FastAPI(
    title="RaceEngAI Web Bridge",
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

# Mount static asset folders if they exist (supports both dev repo & frozen _MEIPASS bundle on all ports)
_BUNDLE_ROOT = get_bundle_dir()
assets_path = _BUNDLE_ROOT / "assets"
if assets_path.exists():
    app.mount("/assets", StaticFiles(directory=str(assets_path)), name="assets")

audio_samples_path = _BUNDLE_ROOT / "audio_samples"
if audio_samples_path.exists():
    app.mount("/audio_samples", StaticFiles(directory=str(audio_samples_path)), name="audio_samples")


@app.get("/")
async def get_index(request: Request):
    server_info = request.scope.get("server")
    server_port = server_info[1] if isinstance(server_info, (tuple, list)) and len(server_info) >= 2 else request.url.port
    host_hdr = request.headers.get("host", "")
    is_phone_port = (server_port == phone_manager.port) or host_hdr.endswith(f":{phone_manager.port}")
    if is_phone_port:
        phone_file = _BUNDLE_ROOT / "phone.html"
        if phone_file.exists():
            return FileResponse(str(phone_file), media_type="text/html")

    preview_file = _BUNDLE_ROOT / "preview.html"
    if preview_file.exists():
        return FileResponse(str(preview_file), media_type="text/html")
    return JSONResponse({"status": "ok", "message": "RaceEngAI Server running. preview.html not found."})


@app.get("/phone")
async def get_phone_companion():
    phone_file = _BUNDLE_ROOT / "phone.html"
    if phone_file.exists():
        return FileResponse(str(phone_file), media_type="text/html")
    return JSONResponse(status_code=404, content={"status": "error", "message": "phone.html not found."})


phone_manager = PhoneCompanionServerManager(
    app,
    port=int(getattr(getattr(telemetry_hub.config, "phone_companion", None), "port", 8765) or 8765),
)


class PhoneToggleRequest(BaseModel):
    enabled: bool = False


def build_phone_status_payload() -> dict:
    port = int(phone_manager.port)
    primary_ip, fallback_ips = get_lan_ipv4_addresses()
    host_ip = primary_ip or "127.0.0.1"
    primary_url = f"http://{host_ip}:{port}"
    fallback_urls = [f"http://{ip}:{port}" for ip in fallback_ips]
    enabled = bool(getattr(getattr(telemetry_hub.config, "phone_companion", None), "enabled", False))
    running = phone_manager.is_running()
    return {
        "enabled": enabled,
        "running": running,
        "port": port,
        "primary_ip": primary_ip,
        "primary_url": primary_url,
        "fallback_urls": fallback_urls,
        "qr_svg": generate_qr_svg(primary_url),
        "firewall_allowed": is_phone_firewall_allowed(port),
        "ui_language": normalize_ui_language(getattr(getattr(telemetry_hub.config, "app", None), "ui_language", "id")),
    }


@app.get("/api/phone/status")
async def get_phone_status():
    return build_phone_status_payload()


@app.post("/api/phone/toggle")
async def post_phone_toggle(req: PhoneToggleRequest):
    want = bool(req.enabled)
    if hasattr(telemetry_hub.config, "phone_companion"):
        telemetry_hub.config.phone_companion.enabled = want
    if want:
        phone_manager.start()
    else:
        phone_manager.stop()
    try:
        save_config(telemetry_hub.config)
    except Exception:
        pass
    return build_phone_status_payload()


@app.post("/api/phone/allow-firewall")
async def post_phone_allow_firewall():
    res = allow_phone_firewall(phone_manager.port)
    return {**build_phone_status_payload(), **res}


@app.get("/api/radio/history")
async def get_radio_history():
    active_profile = radio_hub.get_active_voice_profile()
    return {
        "history": list(getattr(radio_hub, "radio_history", [])[-30:]),
        "state": str(getattr(radio_hub, "current_state", "IDLE") or "IDLE"),
        "engineer_name": active_profile.display_name,
        "active_voice_profile": {
            "engine": active_profile.engine,
            "voice_id": active_profile.voice_id,
            "display_name": active_profile.display_name,
            "language": active_profile.language,
        },
        "is_ai_speaking": time.time() < getattr(radio_hub, "speaking_until_ts", 0.0),
        "ui_language": normalize_ui_language(getattr(getattr(telemetry_hub.config, "app", None), "ui_language", "id")),
    }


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


def _build_settings_response(cfg: AppConfig) -> dict:
    ui_cfg = getattr(cfg, "ui", None)
    hub = globals().get("radio_hub")
    local_tts = getattr(getattr(hub, "tts", None), "local", None) if hub is not None else None
    active_profile = get_active_voice_profile(cfg, local_tts=local_tts)
    return {
        "name": cfg.app.name,
        "language": cfg.app.language,
        "ui_language": normalize_ui_language(getattr(cfg.app, "ui_language", "id")),
        "intro_enabled": bool(getattr(cfg.app, "intro_enabled", True)),
        "intro_sound_enabled": bool(getattr(cfg.app, "intro_sound_enabled", True)),
        "tts_engine": normalize_tts_engine(getattr(cfg.ai, "tts_engine", "cloud")),
        "tts_voice_en": cfg.ai.tts_voice_en,
        "tts_voice_local": normalize_local_kokoro_voice(getattr(cfg.ai, "tts_voice_local", "bm_george")),
        "tts_voice_id": cfg.ai.tts_voice_id,
        "active_voice_profile": {
            "engine": active_profile.engine,
            "voice_id": active_profile.voice_id,
            "display_name": active_profile.display_name,
            "language": active_profile.language,
        },
        "engineer_style": normalize_engineer_style(getattr(cfg.ai, "engineer_style", "adaptive")),
        "groq_stt_model": cfg.ai.groq_stt_model,
        "groq_llm_model": cfg.ai.groq_llm_model,
        "groq_api_key": cfg.ai.groq_api_key or "",
        "poll_rate_hz": cfg.telemetry.poll_rate_hz,
        "mock_telemetry_enabled": cfg.telemetry.mock_telemetry_enabled,
        "input_backend": cfg.input.backend,
        "input_device_index": cfg.input.device_index,
        "ptt_button_index": cfg.input.ptt_button_index,
        "input_mode": cfg.input.mode,
        "keyboard_ptt_key": cfg.input.keyboard_ptt_key,
        "keyboard_fallback_vk": cfg.input.keyboard_fallback_vk,
        "ptt_binding": _config_to_ptt_binding(cfg),
        "input_audio_device_index": cfg.audio.input_device_index,
        "output_audio_device_index": cfg.audio.output_device_index,
        "mic_device": getattr(cfg.audio, "input_device_name", "System default") or "System default",
        "output_device_name": getattr(cfg.audio, "output_device_name", "System default") or "System default",
        "audio_radio_volume": round(float(getattr(cfg.audio, "radio_volume", 1.35)), 2),
        "beep_volume": round(float(getattr(cfg.audio, "beep_volume", 1.0)), 2),
        "ducking_enabled": True,
        "ducking_level": ALWAYS_ON_DUCK_VOLUME,
        "ducking_processes": list(DEFAULT_DUCKING_PROCESSES),
        "phone_companion_enabled": bool(cfg.phone_companion.enabled),
        "phone_companion_port": int(cfg.phone_companion.port),
        "driver_name": ui_cfg.driver_name if ui_cfg else "Zidane",
        "engineer_name": active_profile.display_name,
        "speaking_speed": float(ui_cfg.speaking_speed) if ui_cfg else 1.05,
        "radio_volume": int(ui_cfg.radio_volume) if ui_cfg else 135,
        "opponent_naming": ui_cfg.opponent_naming if ui_cfg else "car_position",
        "startup_greeting": bool(ui_cfg.startup_greeting) if ui_cfg else False,
        "ai_provider": ui_cfg.ai_provider if ui_cfg else "groq",
        "use_ai": bool(ui_cfg.use_ai) if ui_cfg else True,
        "stt_profile": ui_cfg.stt_profile if ui_cfg else "fast",
        "spotter_enabled": bool(ui_cfg.spotter_enabled) if ui_cfg else True,
        "spotter_calls": ui_cfg.spotter_calls if ui_cfg else "normal",
        "spotter_style": ui_cfg.spotter_style if ui_cfg else "classic",
        "spotter_voice": ui_cfg.spotter_voice if ui_cfg else "same",
        "race_updates_enabled": bool(getattr(cfg.race_updates, "enabled", True)),
        "race_updates_frequency": str(getattr(cfg.race_updates, "frequency", "normal") or "normal"),
    }


@app.get("/api/settings")
async def get_settings():
    return _build_settings_response(telemetry_hub.config)


@app.post("/api/settings")
async def post_settings(payload: dict):
    t0 = time.perf_counter()
    cfg = telemetry_hub.config
    if "language" in payload and payload["language"]:
        cfg.app.language = str(payload["language"])
    ui_lang_changed = False
    if "ui_language" in payload and payload["ui_language"]:
        cfg.app.ui_language = normalize_ui_language(payload["ui_language"])
        ui_lang_changed = True
    if "intro_enabled" in payload:
        cfg.app.intro_enabled = _as_bool(payload["intro_enabled"], True)
    if "intro_sound_enabled" in payload:
        cfg.app.intro_sound_enabled = _as_bool(payload["intro_sound_enabled"], True)

    if "tts_engine" in payload and payload["tts_engine"]:
        cfg.ai.tts_engine = normalize_tts_engine(payload["tts_engine"])
    if "tts_voice_en" in payload and payload["tts_voice_en"]:
        cfg.ai.tts_voice_en = str(payload["tts_voice_en"])
    if "tts_voice_local" in payload and payload["tts_voice_local"]:
        cfg.ai.tts_voice_local = normalize_local_kokoro_voice(payload["tts_voice_local"])
    if "tts_voice_id" in payload and payload["tts_voice_id"]:
        cfg.ai.tts_voice_id = str(payload["tts_voice_id"])
    if "engineer_style" in payload and payload["engineer_style"]:
        cfg.ai.engineer_style = normalize_engineer_style(payload["engineer_style"])
    if "groq_stt_model" in payload and payload["groq_stt_model"]:
        cfg.ai.groq_stt_model = str(payload["groq_stt_model"])
    if "groq_llm_model" in payload and payload["groq_llm_model"]:
        cfg.ai.groq_llm_model = str(payload["groq_llm_model"])
    if "groq_api_key" in payload:
        new_key = str(payload["groq_api_key"] or "").strip()
        cfg.ai.groq_api_key = new_key
        cfg_dir = Path(cfg._config_path).parent if getattr(cfg, "_config_path", None) else None
        if is_persistent_user_data_mode() or (cfg_dir is not None and cfg_dir != _CORE_DIR):
            try:
                save_env_key("GROQ_API_KEY", new_key, target_dir=cfg_dir)
            except Exception:
                pass
        if getattr(radio_hub, "stt", None) is not None:
            try:
                radio_hub.stt.close()
                radio_hub.stt = GroqSTT(cfg.ai)
            except Exception:
                pass
        if getattr(radio_hub, "engineer", None) is not None:
            try:
                radio_hub.engineer.update_api_key(new_key)
            except Exception:
                pass

    if "poll_rate_hz" in payload:
        cfg.telemetry.poll_rate_hz = int(payload["poll_rate_hz"])
    if "mock_telemetry_enabled" in payload:
        cfg.telemetry.mock_telemetry_enabled = _as_bool(payload["mock_telemetry_enabled"], False)

    # Controls & Input binding persistence
    if "input_backend" in payload and payload["input_backend"]:
        val = str(payload["input_backend"]).strip().lower()
        if val in ("auto", "pygame", "xinput"):
            cfg.input.backend = val
    if "input_device_index" in payload and payload["input_device_index"] is not None:
        cfg.input.device_index = int(payload["input_device_index"])
    if "ptt_button_index" in payload and payload["ptt_button_index"] is not None:
        cfg.input.ptt_button_index = int(payload["ptt_button_index"])
    if "input_mode" in payload and payload["input_mode"]:
        cfg.input.mode = str(payload["input_mode"])
    if "keyboard_ptt_key" in payload and payload["keyboard_ptt_key"]:
        cfg.input.keyboard_ptt_key = str(payload["keyboard_ptt_key"])
    if "keyboard_fallback_vk" in payload and payload["keyboard_fallback_vk"] is not None:
        cfg.input.keyboard_fallback_vk = int(payload["keyboard_fallback_vk"])
    if "ptt_binding" in payload and isinstance(payload["ptt_binding"], dict):
        _apply_ptt_binding_to_config(cfg, payload["ptt_binding"], listener=global_ptt_listener)
        global_ptt_listener.update_state(global_ptt_listener.is_engine_running, _config_to_ptt_binding(cfg))

    # Audio devices & radio mix / WASAPI ducking persistence
    if "input_audio_device_index" in payload:
        v = payload["input_audio_device_index"]
        cfg.audio.input_device_index = int(v) if v is not None else None
    if "output_audio_device_index" in payload:
        v = payload["output_audio_device_index"]
        cfg.audio.output_device_index = int(v) if v is not None else None
    if "mic_device" in payload and payload["mic_device"] is not None:
        mic_name = str(payload["mic_device"])
        cfg.audio.input_device_name = mic_name
        if "input_audio_device_index" not in payload:
            cfg.audio.input_device_index = _resolve_mic_device_index(mic_name)
    if "output_device_name" in payload and payload["output_device_name"] is not None:
        out_name = str(payload["output_device_name"])
        cfg.audio.output_device_name = out_name
        if "output_audio_device_index" not in payload:
            cfg.audio.output_device_index = resolve_output_device_index(out_name)

    if "audio_radio_volume" in payload and payload["audio_radio_volume"] is not None:
        mult = max(0.0, min(2.0, float(payload["audio_radio_volume"])))
        cfg.audio.radio_volume = round(mult, 2)
        cfg.ui.radio_volume = int(round(mult * 100))
    if "radio_volume" in payload and payload["radio_volume"] is not None:
        raw_rv = float(payload["radio_volume"])
        if raw_rv > 2.5 or ("audio_radio_volume" not in payload and raw_rv in (0.0,) or raw_rv >= 5.0):
            # Percentage format (0..250, e.g. UI slider 135%)
            pct_val = max(0, min(250, int(round(raw_rv))))
            cfg.ui.radio_volume = pct_val
            cfg.audio.radio_volume = round(max(0.0, min(2.0, pct_val / 100.0)), 2)
        else:
            # Multiplier format (0.50..2.00)
            mult = max(0.0, min(2.0, raw_rv))
            cfg.audio.radio_volume = round(mult, 2)
            cfg.ui.radio_volume = int(round(mult * 100))

    if "beep_volume" in payload and payload["beep_volume"] is not None:
        bv = float(payload["beep_volume"])
        if bv > 2.5:
            bv = bv / 100.0
        cfg.audio.beep_volume = round(max(0.0, min(1.5, bv)), 2)

    # Always enforce automatic 50% WASAPI ducking across ACC processes
    cfg.audio.ducking_enabled = True
    cfg.audio.ducking_level = ALWAYS_ON_DUCK_VOLUME
    cfg.audio.ducking_processes = list(DEFAULT_DUCKING_PROCESSES)
    cfg.ducking.enabled = True
    cfg.ducking.duck_volume = ALWAYS_ON_DUCK_VOLUME
    cfg.ducking.target_process = DEFAULT_DUCKING_PROCESSES[0]
    cfg.ducking.target_processes = list(DEFAULT_DUCKING_PROCESSES)

    # Phone companion settings persistence
    if "phone_companion_enabled" in payload:
        cfg.phone_companion.enabled = _as_bool(payload["phone_companion_enabled"], False)
    if "phone_companion_port" in payload and payload["phone_companion_port"] is not None:
        cfg.phone_companion.port = int(payload["phone_companion_port"])

    # UI preferences persistence
    ui_cfg = cfg.ui
    if "driver_name" in payload and payload["driver_name"] is not None:
        ui_cfg.driver_name = str(payload["driver_name"]).strip() or ui_cfg.driver_name
    if "engineer_name" in payload and payload["engineer_name"]:
        ui_cfg.engineer_name = str(payload["engineer_name"])
    if "speaking_speed" in payload and payload["speaking_speed"] is not None:
        ui_cfg.speaking_speed = max(0.8, min(1.5, float(payload["speaking_speed"])))
    if "opponent_naming" in payload and payload["opponent_naming"]:
        ui_cfg.opponent_naming = str(payload["opponent_naming"])
    if "startup_greeting" in payload:
        ui_cfg.startup_greeting = _as_bool(payload["startup_greeting"], False)
    if "ai_provider" in payload and payload["ai_provider"]:
        ui_cfg.ai_provider = str(payload["ai_provider"])
    if "use_ai" in payload:
        ui_cfg.use_ai = _as_bool(payload["use_ai"], True)
    if "stt_profile" in payload and payload["stt_profile"]:
        ui_cfg.stt_profile = str(payload["stt_profile"])
    if "spotter_enabled" in payload:
        ui_cfg.spotter_enabled = _as_bool(payload["spotter_enabled"], True)
    if "spotter_calls" in payload and payload["spotter_calls"]:
        ui_cfg.spotter_calls = str(payload["spotter_calls"])
    if "spotter_style" in payload and payload["spotter_style"]:
        ui_cfg.spotter_style = str(payload["spotter_style"])
    if "spotter_voice" in payload and payload["spotter_voice"]:
        ui_cfg.spotter_voice = str(payload["spotter_voice"])
    if "race_updates_enabled" in payload:
        cfg.race_updates.enabled = _as_bool(payload["race_updates_enabled"], True)
    if "race_updates_frequency" in payload and payload["race_updates_frequency"]:
        freq_val = str(payload["race_updates_frequency"]).strip().lower()
        if freq_val in ("calm", "normal", "frequent"):
            cfg.race_updates.frequency = freq_val

    # Always synchronize canonical engineer_name strictly from the centralized active VoiceProfile
    if any(k in payload for k in ("tts_engine", "tts_voice_local", "tts_voice_en", "tts_voice_id", "language")):
        radio_hub.cancel_pending_greeting("settings_voice_change")
    active_profile = get_active_voice_profile(cfg, local_tts=radio_hub.tts.local)
    ui_cfg.engineer_name = active_profile.display_name

    # Sync shared radio/PTT hub references (strictly non-blocking)
    radio_hub.config = cfg
    radio_hub.sync_audio_config()
    if normalize_tts_engine(getattr(cfg.ai, "tts_engine", "cloud")) == "local":
        prewarm_local_async(radio_hub.tts)
    if getattr(radio_hub, "engineer", None) is not None:
        radio_hub.engineer.config = cfg
    if "race_updates_enabled" in payload or "race_updates_frequency" in payload:
        if "race_updates_enabled" in payload and not cfg.race_updates.enabled:
            if getattr(radio_hub, "proactive_watcher", None) is not None:
                radio_hub.proactive_watcher.reset_periodic_state()
        logger.info(
            "[PROACTIVE] Settings updated live | enabled=%s | freq=%s",
            bool(cfg.race_updates.enabled),
            cfg.race_updates.frequency,
        )
    if any(k in payload for k in ("spotter_enabled", "spotter_style", "spotter_voice", "tts_voice_en", "tts_voice_local", "tts_engine", "language")):
        if not ui_cfg.spotter_enabled or "spotter_enabled" in payload:
            radio_hub.spotter_engine.reset()
        if ui_cfg.spotter_enabled and not os.environ.get("PYTEST_CURRENT_TEST"):
            radio_hub.trigger_spotter_warmup_background(delay_s=0.35)
    global_ptt_listener.update_state(
        global_ptt_listener.is_engine_running,
        profile_updates={
            "driver_name": ui_cfg.driver_name,
            "engineer_name": active_profile.display_name,
            "voice": active_profile.voice_id,
            "speaking_speed": float(ui_cfg.speaking_speed),
            "language": active_profile.language,
            "volume": max(0.0, min(2.0, float(cfg.audio.radio_volume))),
        },
    )

    try:
        save_config(cfg)
    except Exception:
        pass

    if ui_lang_changed:
        try:
            await radio_hub.broadcast({
                "type": "ui_language_changed",
                "ui_language": normalize_ui_language(getattr(cfg.app, "ui_language", "id")),
            })
        except Exception:
            pass

    logger.info(
        "[SETTINGS] Updated keys=%s | engine=%s | elapsed=%.1fms",
        list(payload.keys()) if isinstance(payload, dict) else [],
        normalize_tts_engine(getattr(cfg.ai, "tts_engine", "cloud")),
        (time.perf_counter() - t0) * 1000.0,
    )
    return {
        "status": "ok",
        "settings": _build_settings_response(cfg),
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
    snap_dict = telemetry_hub.serialize_snapshot(snap)
    info = telemetry_hub.track_recorder.get_outline_payload(track_id)
    return {
        "track_id": TrackSplineRecorder.sanitize_track_id(track_id),
        "saved": info["track_outline_saved"],
        "is_track_mapped": info["is_track_mapped"],
        "coord_space": info.get("coord_space", ""),
        "track_name": info.get("track_name", ""),
        "track_outline": info["track_outline"],
        "track_outline_live": info["track_outline_live"],
        "cars": snap_dict.get("cars", []),
    }


def _list_saved_sessions(sessions_dir: Path) -> List[dict]:
    """Lists saved session JSON summaries sorted newest-first."""
    if not sessions_dir.exists():
        return []
    files = sorted(
        (p for p in sessions_dir.glob("*.json") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    items: List[dict] = []
    for p in files:
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                continue
            sess = raw.get("session") or {}
            kpis = raw.get("kpis") or {}
            laps = raw.get("laps") or []
            items.append({
                "filename": p.name,
                "id": sess.get("id") or p.stem,
                "track": sess.get("track") or p.stem.upper(),
                "trackId": sess.get("trackId") or "",
                "type": sess.get("type") or "SESSION",
                "dateTime": sess.get("dateTime") or "",
                "savedAtIso": sess.get("savedAtIso") or "",
                "timestamp": sess.get("timestamp") or int(p.stat().st_mtime),
                "car": sess.get("car") or "GT3 Car",
                "bestLap": kpis.get("bestLap") or "--:--.---",
                "bestLapNumber": kpis.get("bestLapNumber") or "Lap --",
                "avgLapPace": kpis.get("avgLapPace") or "--:--.---",
                "totalLaps": kpis.get("totalLaps") or f"{len(laps)} Laps",
                "totalFuel": kpis.get("totalFuel") or "0.0 L",
                "pitStopLabel": kpis.get("pitStopLabel") or "0 Stop",
                "topSpeed": kpis.get("topSpeed") or "0 km/h",
                "lapCount": len(laps),
                "mtime": p.stat().st_mtime,
            })
        except Exception:
            continue
    return items


@app.get("/api/sessions")
async def get_sessions():
    sessions_dir = telemetry_hub.session_recorder.output_dir
    return {
        "sessions": _list_saved_sessions(sessions_dir),
        "sessions_dir": str(sessions_dir),
    }


@app.get("/api/sessions/latest")
async def get_latest_session():
    sessions_dir = telemetry_hub.session_recorder.output_dir
    items = _list_saved_sessions(sessions_dir)
    if not items:
        return {
            "available": False,
            "filename": None,
            "session_data": None,
            "sessions_count": 0,
        }
    newest_name = items[0]["filename"]
    newest_path = sessions_dir / newest_name
    try:
        data = json.loads(newest_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("session"), dict) and not data["session"].get("filename"):
            data["session"]["filename"] = newest_name
        return {
            "available": True,
            "filename": newest_name,
            "session_data": data,
            "sessions_count": len(items),
        }
    except Exception:
        return {
            "available": False,
            "filename": None,
            "session_data": None,
            "sessions_count": 0,
        }


@app.post("/api/sessions/save")
async def save_active_session():
    saved_path = telemetry_hub.session_recorder.flush_session()
    if saved_path is None or not saved_path.exists():
        return {"status": "no_data", "filename": None, "session_data": None}
    data = json.loads(saved_path.read_text(encoding="utf-8"))
    return {
        "status": "ok",
        "filename": saved_path.name,
        "session_data": data,
    }


@app.get("/api/sessions/{filename}")
async def get_session_by_filename(filename: str):
    safe_name = Path(filename).name
    if safe_name != filename or not safe_name.endswith(".json") or ".." in filename:
        return JSONResponse({"available": False, "error": "Invalid session filename"}, status_code=400)
    target = telemetry_hub.session_recorder.output_dir / safe_name
    if not target.exists() or not target.is_file():
        return JSONResponse({"available": False, "error": "Session not found"}, status_code=404)
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("session"), dict) and not data["session"].get("filename"):
            data["session"]["filename"] = safe_name
        return {
            "available": True,
            "filename": safe_name,
            "session_data": data,
        }
    except Exception as exc:
        return JSONResponse({"available": False, "error": str(exc)}, status_code=500)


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
    if not req.is_running:
        radio_hub.cancel_pending_greeting("engine_stopped")
    active_profile = radio_hub.get_active_voice_profile()
    global_ptt_listener.update_state(
        req.is_running,
        req.ptt_binding,
        profile_updates={
            "driver_name": req.driver_name,
            "engineer_name": active_profile.display_name,
            "voice": active_profile.voice_id,
            "speaking_speed": req.speaking_speed,
            "language": active_profile.language,
            "volume": req.volume,
        },
    )
    return {
        "status": "ok",
        "is_running": global_ptt_listener.is_engine_running,
        "ptt_binding": global_ptt_listener.binding,
        "active_voice_profile": {
            "engine": active_profile.engine,
            "voice_id": active_profile.voice_id,
            "display_name": active_profile.display_name,
            "language": active_profile.language,
        },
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
        transcription = await asyncio.to_thread(
            radio_hub.stt._client.audio.transcriptions.create,
            file=(f"ptt.{ext}", audio_bytes, mime),
            model=radio_hub.config.ai.groq_stt_model,
            prompt=radio_hub.stt.RACING_PROMPT,
            temperature=0.0,
            response_format="json",
        )
        text = transcription.text if hasattr(transcription, "text") else str(transcription)
        return {"text": text.strip()}
    except Exception as exc:
        offline = is_network_offline_error(exc)
        return {
            "text": "",
            "error": str(exc),
            "offline": offline,
            "message": OFFLINE_RADIO_MESSAGE if offline else "",
        }


@app.get("/api/audio/devices")
async def get_audio_devices():
    return list_audio_devices()


@app.post("/api/radio/duck")
async def post_radio_duck(payload: dict):
    active = _as_bool(payload.get("active") if isinstance(payload, dict) else False, False)
    reason = str((payload.get("reason") if isinstance(payload, dict) else None) or "ui")
    if active:
        await asyncio.to_thread(radio_hub.ducker.acquire_duck, reason)
    else:
        await asyncio.to_thread(radio_hub.ducker.release_duck, reason)
    return {
        "status": "ok",
        "is_ducked": radio_hub.ducker.is_ducked,
        "ducking_enabled": True,
        "ducking_level": ALWAYS_ON_DUCK_VOLUME,
    }


@app.post("/api/radio/playback")
async def post_radio_playback(payload: dict):
    """Coordinates WebView `<audio>` playback with the single-channel RadioAudioQueue."""
    active = _as_bool(payload.get("active") if isinstance(payload, dict) else False, False)
    reason = str((payload.get("reason") if isinstance(payload, dict) else None) or "web_radio")
    if active:
        await asyncio.to_thread(radio_hub.audio_queue.begin_external_playback, reason)
    else:
        await asyncio.to_thread(radio_hub.audio_queue.end_external_playback, reason)
    return {
        "status": "ok",
        "is_ducked": radio_hub.ducker.is_ducked,
        "queue_busy": radio_hub.audio_queue.is_busy,
        "ducking_level": ALWAYS_ON_DUCK_VOLUME,
    }


@app.post("/api/audio/test")
async def post_audio_test():
    """Tests automatic 50% WASAPI ACC ducking, crisp PTT chirp, and vocal DSP voice sample."""
    audio_cfg = getattr(radio_hub.config, "audio", None)
    sr = int(getattr(audio_cfg, "playback_sample_rate", 24000) or 24000)
    beep_vol = float(getattr(audio_cfg, "beep_volume", 1.0) if audio_cfg is not None else 1.0)
    radio_vol = float(getattr(audio_cfg, "radio_volume", 1.35) if audio_cfg is not None else 1.35)
    active_profile = radio_hub.get_active_voice_profile()
    voice = active_profile.voice_id
    speed = float(getattr(radio_hub.config.ui, "speaking_speed", 1.05) or 1.05)

    def _play_test_sync():
        radio_hub.ducker.acquire_duck("audio_test")
        open_pcm = RadioSquelchSynthesizer.generate_ptt_open_beep(
            sample_rate=sr, beep_volume=beep_vol, radio_volume=radio_vol
        )
        if len(open_pcm) > 0:
            radio_hub.player.play(open_pcm, sr, blocking=True)

    audio_b64 = None
    try:
        await asyncio.to_thread(_play_test_sync)
        pcm_audio, out_sr, audio_b64 = await radio_hub.synthesize_processed_radio(
            "Radio check. Audio ducking and vocal boost active, loud and clear.",
            voice,
            speaking_speed=speed,
            include_squelch=True,
        )
        if pcm_audio is not None and len(pcm_audio) > 0 and not audio_b64:
            radio_hub.audio_queue.enqueue(pcm_audio, out_sr, channel="engineer", text="Audio test", priority=1)
        if not audio_b64:
            close_pcm = RadioSquelchSynthesizer.generate_ptt_close_beep(
                sample_rate=sr, beep_volume=beep_vol, radio_volume=radio_vol
            )
            await asyncio.to_thread(radio_hub.player.play, close_pcm, sr, True)
    finally:
        if not audio_b64:
            await asyncio.to_thread(radio_hub.ducker.release_duck, "audio_test")

    return {
        "status": "ok",
        "audio_base64": audio_b64,
        "is_ducked": radio_hub.ducker.is_ducked,
        "ducking_enabled": True,
        "ducking_level": ALWAYS_ON_DUCK_VOLUME,
        "radio_volume": radio_vol,
        "beep_volume": beep_vol,
        "ducking_processes": list(DEFAULT_DUCKING_PROCESSES),
    }


@app.post("/api/radio/tts")
async def post_radio_tts(req: RadioTTSRequest):
    if not req.text or not req.text.strip():
        return {"audio_base64": None}
    raw_voice = str(req.voice or "").strip()
    active_profile = radio_hub.get_active_voice_profile()
    cfg_engine = active_profile.engine
    req_engine = normalize_tts_engine(req.tts_engine) if req.tts_engine is not None else cfg_engine
    explicit_local = raw_voice in VALID_LOCAL_KOKORO_VOICES
    if (req.tts_engine is not None and req_engine == "local") or explicit_local:
        if not radio_hub.tts.local.files_present():
            return JSONResponse(
                status_code=409,
                content={
                    "ok": False,
                    "reason": "model_not_installed",
                    "audio_base64": None,
                },
            )
    try:
        lang_cur = str(active_profile.language or "en").lower()
        if req.tts_engine is None:
            chosen_voice = active_profile.voice_id
            req_engine = active_profile.engine
        elif req_engine == "local" and not lang_cur.startswith("id"):
            chosen_voice = (
                raw_voice
                if explicit_local
                else normalize_local_kokoro_voice(getattr(radio_hub.config.ai, "tts_voice_local", "bm_george"))
            )
        else:
            chosen_voice = raw_voice or "en-GB-RyanNeural"

        if req.tts_engine is not None and req_engine != cfg_engine:
            local_arg = chosen_voice if req_engine == "local" else None
            _pcm, _sr, audio_b64 = await radio_hub.synthesize_processed_radio(
                req.text.strip(),
                chosen_voice,
                speaking_speed=float(req.speaking_speed or 1.05),
                include_squelch=True,
                engine_pref=req_engine,
                local_voice=local_arg,
            )
        else:
            _pcm, _sr, audio_b64 = await radio_hub.synthesize_processed_radio(
                req.text.strip(),
                chosen_voice,
                speaking_speed=float(req.speaking_speed or 1.05),
                include_squelch=True,
            )
        if audio_b64:
            return {"audio_base64": audio_b64}
    except Exception:
        pass
    return {"audio_base64": None}


def _build_preview_tail_and_dsp_params():
    audio_cfg = getattr(radio_hub.config, "audio", None)
    sr = int(getattr(audio_cfg, "playback_sample_rate", 24000) or 24000)
    radio_vol = float(getattr(audio_cfg, "radio_volume", 1.35) if audio_cfg is not None else 1.35)
    beep_vol = float(getattr(audio_cfg, "beep_volume", 1.0) if audio_cfg is not None else 1.0)
    tail_pcm = None
    if getattr(radio_hub.config.dsp, "mic_clicks_enabled", True) and radio_vol > 0.0:
        tail_pcm = radio_hub.squelch.generate_ptt_close_beep(
            sample_rate=sr,
            beep_volume=min(1.0, beep_vol * 0.75),
            radio_volume=radio_vol,
        )
    dsp_enabled = bool(getattr(radio_hub.config.dsp, "enabled", True))
    return sr, radio_vol, dsp_enabled, tail_pcm


def _resolve_bundled_cloud_sample_path(cloud_voice: str) -> Optional[Path]:
    sample_name = CLOUD_PREVIEW_SAMPLE_FILES.get(str(cloud_voice or "").strip())
    if not sample_name:
        return None
    for base in (get_bundle_dir() / "audio_samples", _PROJECT_ROOT / "audio_samples"):
        cand = base / sample_name
        if cand.is_file():
            return cand
    return None


@app.post("/api/voice/preview")
async def post_voice_preview(req: VoicePreviewRequest):
    """
    Synthesizes or serves a cached preview clip for the requested engine + voice_id.
    Checks unified `{user_data_dir}/preview_cache/{engine}_{voice_id}_v1.wav` FIRST so
    repeated previews play in <50 ms, and never falls back silently to Cloud Edge-TTS
    when `tts_engine == "local"`.
    """
    engine = normalize_tts_engine(req.tts_engine or getattr(radio_hub.config.ai, "tts_engine", "cloud"))
    raw_voice = str(req.voice_id or req.voice or "").strip()
    speed = max(0.8, min(1.5, float(req.speaking_speed or getattr(getattr(radio_hub.config, "ui", None), "speaking_speed", 1.05) or 1.05)))
    custom_text = str(req.text or "").strip()
    preview_text = custom_text or DEFAULT_LOCAL_PREVIEW_TEXT
    use_cache = (preview_text == DEFAULT_LOCAL_PREVIEW_TEXT)
    t_prev = time.perf_counter()

    if engine == "local":
        local_tts = radio_hub.tts.local
        voice_id = raw_voice or normalize_local_kokoro_voice(getattr(radio_hub.config.ai, "tts_voice_local", "bm_george"))
        if not local_tts.files_present():
            return JSONResponse(
                status_code=409,
                content={
                    "ok": False,
                    "reason": "model_not_installed",
                    "tts_engine": "local",
                    "voice_id": voice_id,
                    "message": "Download the Kokoro voice model (~88 MB) first to preview local voices.",
                },
            )
        if not local_tts.is_ready():
            reason = "deps_missing" if not local_tts.deps_available() else "model_not_installed"
            return JSONResponse(
                status_code=409,
                content={
                    "ok": False,
                    "reason": reason,
                    "tts_engine": "local",
                    "voice_id": voice_id,
                    "message": "Local Kokoro runtime or model files are not ready.",
                },
            )

        is_valid, err_reason, valid_pool = local_tts.validate_voice_id(voice_id)
        if not is_valid:
            return JSONResponse(
                status_code=400,
                content={
                    "ok": False,
                    "reason": err_reason or "invalid_voice",
                    "tts_engine": "local",
                    "voice_id": voice_id,
                    "valid_voices": valid_pool,
                    "message": f"Voice '{voice_id}' is not available in the installed Kokoro voice bundle.",
                },
            )

        cache_path = get_voice_preview_cache_path("local", voice_id)
        if use_cache:
            cached_uri = await asyncio.to_thread(read_cached_wav_base64, cache_path)
            if cached_uri:
                logger.info(
                    "[PREVIEW] Instant disk cache hit engine=local voice='%s' elapsed=%.1fms",
                    voice_id,
                    (time.perf_counter() - t_prev) * 1000.0,
                )
                return {
                    "ok": True,
                    "tts_engine": "local",
                    "voice_id": voice_id,
                    "cached": True,
                    "source": "preview_cache",
                    "cache_path": str(cache_path),
                    "audio_base64": cached_uri,
                }

        try:
            pcm, src_sr = await local_tts.synthesize_to_pcm(
                preview_text,
                voice=voice_id,
                speaking_speed=speed,
            )
        except Exception as exc:
            logger.exception("[TTS-LOCAL] Preview synthesis failed for voice='%s'", voice_id)
            return JSONResponse(
                status_code=500,
                content={
                    "ok": False,
                    "reason": "synthesis_failed",
                    "tts_engine": "local",
                    "voice_id": voice_id,
                    "message": str(exc),
                },
            )

        if pcm is None or len(pcm) == 0:
            return JSONResponse(
                status_code=500,
                content={
                    "ok": False,
                    "reason": "synthesis_failed",
                    "tts_engine": "local",
                    "voice_id": voice_id,
                    "message": "Local Kokoro returned empty audio.",
                },
            )

        sr, radio_vol, dsp_enabled, tail_pcm = _build_preview_tail_and_dsp_params()
        _proc_pcm, _out_sr, wav_b64 = await asyncio.to_thread(
            process_tts_pcm_samples,
            pcm,
            radio_hub.dsp,
            src_sr,
            sr,
            radio_vol,
            dsp_enabled,
            tail_pcm,
            True,
        )
        if not wav_b64:
            return JSONResponse(
                status_code=500,
                content={
                    "ok": False,
                    "reason": "synthesis_failed",
                    "tts_engine": "local",
                    "voice_id": voice_id,
                    "message": "Failed to encode local WAV preview.",
                },
            )

        if use_cache:
            await asyncio.to_thread(write_cached_wav_from_base64, cache_path, wav_b64)

        logger.info(
            "[PREVIEW] Synthesized engine=local voice='%s' elapsed=%.1fms",
            voice_id,
            (time.perf_counter() - t_prev) * 1000.0,
        )
        return {
            "ok": True,
            "tts_engine": "local",
            "voice_id": voice_id,
            "cached": False,
            "source": "kokoro_onnx",
            "cache_path": str(cache_path),
            "audio_base64": wav_b64,
        }

    # Cloud Edge-TTS preview path (check preview_cache FIRST -> bundled MP3 -> live Edge-TTS)
    lang_cur = str(getattr(radio_hub.config.app, "language", "en") or "en").lower()
    fallback_cloud = (
        radio_hub.config.ai.tts_voice_id
        if (lang_cur.startswith("id") and radio_hub.config.ai.tts_voice_id)
        else (radio_hub.config.ai.tts_voice_en or "en-GB-RyanNeural")
    )
    cloud_voice = raw_voice if (raw_voice and raw_voice not in VALID_LOCAL_KOKORO_VOICES) else fallback_cloud
    cache_path = get_voice_preview_cache_path("cloud", cloud_voice)

    if use_cache:
        cached_uri = await asyncio.to_thread(read_cached_wav_base64, cache_path)
        if cached_uri:
            logger.info(
                "[PREVIEW] Instant disk cache hit engine=cloud voice='%s' elapsed=%.1fms",
                cloud_voice,
                (time.perf_counter() - t_prev) * 1000.0,
            )
            return {
                "ok": True,
                "tts_engine": "cloud",
                "voice_id": cloud_voice,
                "cached": True,
                "source": "preview_cache",
                "cache_path": str(cache_path),
                "audio_base64": cached_uri,
            }

        bundled_mp3_path = _resolve_bundled_cloud_sample_path(cloud_voice)
        if bundled_mp3_path is not None:
            try:
                mp3_bytes = await asyncio.to_thread(bundled_mp3_path.read_bytes)
                if mp3_bytes:
                    sr, radio_vol, dsp_enabled, tail_pcm = _build_preview_tail_and_dsp_params()
                    _proc_pcm, _out_sr, wav_b64 = await asyncio.to_thread(
                        process_tts_mp3_bytes,
                        mp3_bytes,
                        radio_hub.dsp,
                        sr,
                        radio_vol,
                        dsp_enabled,
                        tail_pcm,
                        True,
                    )
                    if wav_b64:
                        await asyncio.to_thread(write_cached_wav_from_base64, cache_path, wav_b64)
                        logger.info("[PREVIEW] Decoded bundled sample voice='%s' (%s)", cloud_voice, bundled_mp3_path.name)
                        return {
                            "ok": True,
                            "tts_engine": "cloud",
                            "voice_id": cloud_voice,
                            "cached": False,
                            "source": "bundled_sample",
                            "cache_path": str(cache_path),
                            "audio_base64": wav_b64,
                        }
            except Exception:
                logger.debug("[PREVIEW] Bundled Cloud sample decode failed for %s; falling back to Edge-TTS", cloud_voice)

    try:
        _pcm, _sr, audio_b64 = await radio_hub.synthesize_processed_radio(
            preview_text,
            cloud_voice,
            speaking_speed=speed,
            include_squelch=True,
            engine_pref="cloud",
        )
        if audio_b64:
            if use_cache:
                await asyncio.to_thread(write_cached_wav_from_base64, cache_path, audio_b64)
            return {
                "ok": True,
                "tts_engine": "cloud",
                "voice_id": cloud_voice,
                "cached": False,
                "source": "edge_tts",
                "cache_path": str(cache_path),
                "audio_base64": audio_b64,
            }
    except Exception:
        pass
    return JSONResponse(
        status_code=503,
        content={
            "ok": False,
            "reason": "cloud_synthesis_failed",
            "tts_engine": "cloud",
            "voice_id": cloud_voice,
            "audio_base64": None,
        },
    )


@app.post("/api/radio/greeting")
async def post_radio_greeting(req: Optional[RadioGreetingRequest] = None):
    body = req or RadioGreetingRequest()
    return await radio_hub.dispatch_startup_greeting(
        driver_name=body.driver_name,
        speaking_speed=body.speaking_speed,
        generate_audio=body.generate_audio,
        play_backend=body.play_backend,
    )


@app.post("/api/radio/query")
async def post_radio_query(req: RadioQueryRequest):
    res = await radio_hub.process_query(
        query=req.query,
        language=req.language,
        driver_name=req.driver_name,
        engineer_name=req.engineer_name,
        voice=req.voice,
        speaking_speed=req.speaking_speed,
        generate_audio=req.generate_audio,
        client_turn_id=req.client_turn_id,
    )
    return res


@app.get("/api/tts/local/status")
async def get_local_tts_status():
    """Returns installation, download progress, and voice catalog for Local Kokoro INT8 ONNX."""
    return radio_hub.tts.local.get_status()


@app.post("/api/tts/local/download")
async def download_local_tts_models():
    """Starts asynchronous background download of Kokoro INT8 model + voices into user data dir."""
    return radio_hub.tts.local.start_download_background()


@app.post("/api/desktop-shortcut")
async def create_desktop_shortcut():
    """Create a Windows Desktop shortcut (.lnk) for RaceEngAI."""
    if os.name != "nt":
        return JSONResponse(status_code=400, content={"status": "error", "message": "Shortcut desktop hanya didukung di Windows."})

    import subprocess

    exe_candidate = _PROJECT_ROOT / "dist" / "RaceEngAI" / "RaceEngAI.exe"
    legacy_exe_candidate = _PROJECT_ROOT / "dist" / "RaceEng AI" / "RaceEng AI.exe"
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
    elif legacy_exe_candidate.exists():
        target_path = str(legacy_exe_candidate)
        arguments = ""
        working_dir = str(legacy_exe_candidate.parent)
        icon_path = str(legacy_exe_candidate)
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
        "$lnkPath = Join-Path $desktop 'RaceEngAI.lnk'; "
        "$ws = New-Object -ComObject WScript.Shell; "
        "$sc = $ws.CreateShortcut($lnkPath); "
        f"$sc.TargetPath = '{_ps_esc(target_path)}'; "
        f"$sc.Arguments = '{_ps_esc(arguments)}'; "
        f"$sc.WorkingDirectory = '{_ps_esc(working_dir)}'; "
        f"$sc.IconLocation = '{_ps_esc(icon_path)},0'; "
        "$sc.Description = 'RaceEngAI - AI Race Engineer'; "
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
_DEFAULT_OVERLAY_WIDGETS: List[dict] = [
    {"type": "position", "x": 2, "y": 3, "w": 16, "h": 13, "opacity": 90},
    {"type": "delta", "x": 42, "y": 3, "w": 16, "h": 11, "opacity": 90},
    {"type": "radio", "x": 72, "y": 3, "w": 26, "h": 18, "opacity": 92},
    {"type": "tyres", "x": 2, "y": 74, "w": 18, "h": 22, "opacity": 90},
    {"type": "relative", "x": 74, "y": 74, "w": 24, "h": 22, "opacity": 90},
]
_DEFAULT_OVERLAY_PROFILES: List[str] = ["Race", "Qualifying", "Practice"]

_overlay_state: dict = {
    "enabled": False,
    "is_running": False,
    "profile": str(getattr(getattr(telemetry_hub.config, "overlay", None), "profile", "Race") or "Race"),
    "widgets": [dict(w) for w in _DEFAULT_OVERLAY_WIDGETS],
}
_overlay_layouts_store: dict = {
    "active_profile": _overlay_state["profile"],
    "profiles": list(_DEFAULT_OVERLAY_PROFILES),
    "layouts": {_overlay_state["profile"]: [dict(w) for w in _DEFAULT_OVERLAY_WIDGETS]},
}


def _load_overlay_layout_store() -> None:
    """Loads persisted Edit Layout presets & blocks from overlay_layout.json if present."""
    path = get_overlay_layout_path()
    if not path.exists():
        return
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return
        profiles = raw.get("profiles")
        if isinstance(profiles, list) and profiles:
            _overlay_layouts_store["profiles"] = [str(p) for p in profiles if str(p).strip()]
        layouts = raw.get("layouts")
        if isinstance(layouts, dict):
            cleaned_layouts = {}
            for k, v in layouts.items():
                if isinstance(v, list):
                    cleaned_layouts[str(k)] = [dict(item) for item in v if isinstance(item, dict)]
            if cleaned_layouts:
                _overlay_layouts_store["layouts"] = cleaned_layouts
        active = str(raw.get("active_profile") or _overlay_state.get("profile") or "Race")
        _overlay_layouts_store["active_profile"] = active
        _overlay_state["profile"] = active
        if active in _overlay_layouts_store["layouts"]:
            _overlay_state["widgets"] = [dict(w) for w in _overlay_layouts_store["layouts"][active]]
        # Keep overlay.enabled default OFF on fresh launch as designed
        _overlay_state["enabled"] = False
    except Exception:
        pass


def _save_overlay_layout_store() -> None:
    """Atomically persists overlay presets & widget blocks to overlay_layout.json."""
    try:
        path = get_overlay_layout_path()
        atomic_write_text(path, json.dumps(_overlay_layouts_store, indent=2), encoding="utf-8")
    except Exception:
        pass


_load_overlay_layout_store()

_overlay_controller_cb = None
_overlay_reload_cb = None
_overlay_debug_cb = None


def set_overlay_controller(cb, reload_cb=None, debug_cb=None):
    """Registers desktop overlay window show/hide and layout-reload callbacks from run.py."""
    global _overlay_controller_cb, _overlay_reload_cb, _overlay_debug_cb
    _overlay_controller_cb = cb
    _overlay_reload_cb = reload_cb
    _overlay_debug_cb = debug_cb


def get_overlay_layout_widgets() -> List[dict]:
    """Thread-safe getter returning the active Edit Layout widget blocks."""
    return [dict(w) for w in (_overlay_state.get("widgets") or []) if isinstance(w, dict)]


def get_overlay_live_state() -> dict:
    """Thread-safe in-memory telemetry & radio snapshot getter for TkOverlayHUD."""
    snap = telemetry_hub.latest_snapshot
    track_id = getattr(snap, "track_id", "") or TrackSplineRecorder.sanitize_track_id(snap.track)
    outline_info = telemetry_hub.track_recorder.get_outline_payload(track_id)
    is_ai_speaking = time.time() < getattr(radio_hub, "speaking_until_ts", 0.0)
    return {
        "is_live": bool(snap.is_live),
        "position": int(snap.position),
        "completed_laps": int(snap.completed_laps),
        "total_laps": int(snap.total_laps),
        "current_lap_time": str(getattr(snap, "current_lap_time", "--:--.---") or "--:--.---"),
        "best_lap_time": str(snap.best_lap_time or "--:--.---"),
        "last_lap_time": str(snap.last_lap_time or "--:--.---"),
        "gear_str": str(snap.gear_str or "N"),
        "speed_kmh": float(snap.speed_kmh or 0.0),
        "rpm": int(snap.rpm or 0),
        "max_rpm": 8500,
        "throttle_input": float(getattr(snap, "throttle_input", 0.0) or 0.0),
        "brake_input": float(snap.brake_input or 0.0),
        "lateral_g": float(snap.lateral_g or 0.0),
        "flag": int(snap.flag or 0),
        "track": str(snap.track or "Not Connected"),
        "track_outline": outline_info.get("track_outline") or [],
        "is_track_mapped": bool(outline_info.get("is_track_mapped")),
        "cars": list(getattr(snap, "cars", []) or []),
        "tyres_psi": list(snap.tyres_psi or [0.0, 0.0, 0.0, 0.0]),
        "tyres_temp": list(snap.tyres_temp or [0.0, 0.0, 0.0, 0.0]),
        "fuel_liters": float(snap.fuel_liters or 0.0),
        "fuel_per_lap": float(snap.fuel_per_lap or 0.0),
        "laps_remaining": float(snap.laps_remaining or 0.0),
        "gap_ahead": float(snap.gap_ahead or 0.0),
        "gap_behind": float(snap.gap_behind or 0.0),
        "engineer_name": radio_hub.get_active_voice_profile().display_name,
        "radio_text": str(getattr(radio_hub, "latest_radio_text", "Radio standby...") or "Radio standby..."),
        "radio_state": str(getattr(radio_hub, "current_state", "IDLE") or "IDLE"),
        "is_ai_speaking": is_ai_speaking,
    }


class OverlayConfigRequest(BaseModel):
    enabled: bool = False
    is_running: Optional[bool] = None
    profile: str = "Race"
    widgets: Optional[List[dict]] = None
    profiles: Optional[List[str]] = None
    layouts: Optional[Dict[str, List[dict]]] = None


class OverlayToggleRequest(BaseModel):
    enabled: Optional[bool] = None


def _apply_overlay_visibility(enabled: bool) -> bool:
    _overlay_state["enabled"] = bool(enabled)
    should_show = bool(_overlay_state["enabled"])
    if _overlay_controller_cb is not None:
        try:
            _overlay_controller_cb(should_show)
        except Exception:
            pass
    return should_show


def _notify_overlay_reload() -> None:
    if _overlay_reload_cb is not None:
        try:
            _overlay_reload_cb()
        except Exception:
            pass


@app.get("/api/overlay/config")
async def get_overlay_config():
    return {
        **_overlay_state,
        "active_profile": _overlay_layouts_store.get("active_profile", _overlay_state["profile"]),
        "profiles": _overlay_layouts_store.get("profiles", list(_DEFAULT_OVERLAY_PROFILES)),
        "layouts": _overlay_layouts_store.get("layouts", {}),
    }


@app.get("/api/overlay/status")
async def get_overlay_status():
    dbg = None
    if _overlay_debug_cb is not None:
        try:
            dbg = _overlay_debug_cb()
        except Exception:
            pass
    return {
        "enabled": bool(_overlay_state["enabled"]),
        "showing": bool(_overlay_state["enabled"]),
        "is_running": bool(_overlay_state["is_running"]),
        "profile": _overlay_state["profile"],
        "widgets": _overlay_state["widgets"],
        "debug": dbg,
    }


@app.post("/api/overlay/toggle")
async def post_overlay_toggle(req: Optional[OverlayToggleRequest] = None):
    next_enabled = (not bool(_overlay_state["enabled"])) if (req is None or req.enabled is None) else bool(req.enabled)
    showing = _apply_overlay_visibility(next_enabled)
    return {"status": "ok", "enabled": showing, "showing": showing, "overlay": _overlay_state}


@app.post("/api/overlay/config")
async def post_overlay_config(req: OverlayConfigRequest):
    if req.is_running is not None:
        _overlay_state["is_running"] = bool(req.is_running)
    prev_profile = _overlay_state.get("profile")
    target_profile = req.profile or "Race"
    _overlay_state["profile"] = target_profile
    _overlay_layouts_store["active_profile"] = target_profile
    layout_changed = (target_profile != prev_profile)

    if req.profiles is not None:
        cleaned_profiles = [str(p).strip() for p in req.profiles if str(p).strip()]
        if cleaned_profiles:
            _overlay_layouts_store["profiles"] = cleaned_profiles
            # Drop layouts for deleted profiles cleanly
            _overlay_layouts_store["layouts"] = {
                k: v for k, v in (_overlay_layouts_store.get("layouts") or {}).items()
                if k in cleaned_profiles or k == target_profile
            }

    if req.layouts is not None:
        for k, v in req.layouts.items():
            if isinstance(v, list):
                _overlay_layouts_store.setdefault("layouts", {})[str(k)] = [
                    dict(w) for w in v if isinstance(w, dict)
                ]

    if req.widgets is not None:
        widget_list = [dict(w) for w in req.widgets if isinstance(w, dict)]
        _overlay_state["widgets"] = widget_list
        _overlay_layouts_store.setdefault("layouts", {})[target_profile] = widget_list
        layout_changed = True
    elif target_profile in (_overlay_layouts_store.get("layouts") or {}):
        _overlay_state["widgets"] = [dict(w) for w in _overlay_layouts_store["layouts"][target_profile]]

    if target_profile not in (_overlay_layouts_store.get("profiles") or []):
        _overlay_layouts_store.setdefault("profiles", list(_DEFAULT_OVERLAY_PROFILES)).append(target_profile)

    if layout_changed or req.profiles is not None or req.layouts is not None:
        _save_overlay_layout_store()
        try:
            telemetry_hub.config.overlay.profile = target_profile
            save_config(telemetry_hub.config)
        except Exception:
            pass

    should_show = _apply_overlay_visibility(bool(req.enabled))
    if layout_changed:
        _notify_overlay_reload()
    return {
        "status": "ok",
        "showing": should_show,
        "overlay": {
            **_overlay_state,
            "active_profile": _overlay_layouts_store.get("active_profile", target_profile),
            "profiles": _overlay_layouts_store.get("profiles", list(_DEFAULT_OVERLAY_PROFILES)),
            "layouts": _overlay_layouts_store.get("layouts", {}),
        },
    }


@app.get("/overlay")
async def get_overlay_hud():
    from fastapi.responses import HTMLResponse
    html = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="color-scheme" content="normal" />
  <title>RaceEngAI HUD Overlay</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    html, body, #overlay-root, #hud-root, .overlay-wrapper {
      width: 100vw;
      height: 100vh;
      overflow: hidden;
      background: transparent !important;
      background-color: rgba(0, 0, 0, 0) !important;
      color-scheme: normal !important;
      backdrop-filter: none !important;
      -webkit-backdrop-filter: none !important;
      font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
      color: #F4F6F9;
      pointer-events: none !important;
      user-select: none;
      -webkit-app-region: no-drag;
    }
    #overlay-root { position: relative; }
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
      pointer-events: none !important;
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
  <div id="overlay-root" class="overlay-wrapper"></div>
  <script>
    let latestSnap = {};
    let latestRadio = { engineer: 'ALEX', text: 'Radio standby...' };
    let currentWidgets = [];
    let overlayEnabled = false;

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
      const root = document.getElementById('overlay-root') || document.getElementById('hud-root');
      if (!root) return;
      if (!overlayEnabled) {
        root.innerHTML = '';
        root.style.display = 'none';
        return;
      }
      root.style.display = 'block';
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
          const validCars = cars.filter(c => typeof c.x === 'number' && typeof c.z === 'number');
          const allCoords = pts.concat(validCars.map(c => [c.x, c.z]));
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

            const player = validCars.find(c => c.is_player);
            for (const c of validCars) {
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
          overlayEnabled = Boolean(cfg.enabled);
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
            latestRadio = { engineer: (msg.sender || msg.engineer_name || 'ALEX').toUpperCase(), text: msg.text };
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
                if action in ["ptt_start", "ptt_stop", "ptt_done"]:
                    await radio_hub.handle_ptt(action)
                elif action == "query":
                    query_text = msg.get("query", "")
                    lang = msg.get("language", "en")
                    driver = msg.get("driver_name", "Driver")
                    res = await radio_hub.process_query(query_text, language=lang, driver_name=driver)
                    await websocket.send_json({
                        "type": "engineer_reply",
                        "id": res.get("id"),
                        "role": res.get("role", "engineer"),
                        "sender": res.get("sender"),
                        "engine": res.get("engine"),
                        "voice_id": res.get("voice_id"),
                        "text": res["reply"],
                        "timestamp": res.get("timestamp"),
                        "source": res.get("source", "ptt_engineer"),
                        "query": query_text,
                        "reply": res["reply"],
                        "audio_base64": res.get("audio_base64"),
                        "is_fast": res.get("is_fast", True),
                    })
            except Exception:
                pass
    except WebSocketDisconnect:
        radio_hub.disconnect(websocket)
    except Exception:
        radio_hub.disconnect(websocket)
