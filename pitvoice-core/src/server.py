"""
PitVoice Pro: Web Bridge Server & Real-Time Telemetry Streaming.
FastAPI and WebSocket bridge connecting ACC Shared Memory to the Web Dashboard.
"""

import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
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
from src.speech import EdgeTTSWrapper
from src.proactive_watcher import RadioState, RadioCoordinator


class RadioQueryRequest(BaseModel):
    query: str
    language: str = "en"
    driver_name: str = "Driver"
    generate_audio: bool = True


class RadioHub:
    """
    Manages push-to-talk states, driver queries, and AI race engineer voice synthesis.
    """
    def __init__(self, config: Optional[AppConfig] = None):
        self.config: AppConfig = config or load_config()
        self.engineer: RaceEngineer = RaceEngineer(self.config)
        self.tts: EdgeTTSWrapper = EdgeTTSWrapper()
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

    async def process_query(self, query: str, language: str = "en", driver_name: str = "Driver", generate_audio: bool = True) -> dict:
        snap = telemetry_hub.latest_snapshot
        if language:
            self.config.app.language = language
        reply_text, is_fast, stats = self.engineer.process_query(query, snap)
        
        audio_base64 = None
        if generate_audio and reply_text:
            try:
                voice = self.config.ai.tts_voice_id if language == "id" else self.config.ai.tts_voice_en
                mp3_bytes = await self.tts._stream_edge_tts_mp3(reply_text, voice)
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


# Global telemetry and radio hubs
telemetry_hub = TelemetryHub()
radio_hub = RadioHub()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    telemetry_hub.start()
    yield
    # Shutdown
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


@app.post("/api/radio/query")
async def post_radio_query(req: RadioQueryRequest):
    res = await radio_hub.process_query(
        query=req.query,
        language=req.language,
        driver_name=req.driver_name,
        generate_audio=req.generate_audio
    )
    return res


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
