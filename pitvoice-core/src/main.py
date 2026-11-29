"""
PitVoice Pro: Master Orchestrator, Radio Coordinator, and 5-Tab Interactive Terminal UI.
Assetto Corsa Competizione (ACC) AI Race Engineer.
"""

import asyncio
import os
os.environ["SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS"] = "1"
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
from colorama import Fore, Back, Style, init

# Ensure pitvoice-core root directory is in sys.path
_CORE_DIR = Path(__file__).resolve().parent.parent
if str(_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(_CORE_DIR))

from src.config import load_config, AppConfig
from src.telemetry import (
    TelemetrySnapshot,
    BaseTelemetryProvider,
    create_telemetry_provider,
    MockTelemetryProvider,
    LiveSharedMemoryProvider
)
from src.audio_io import (
    RadioDSPFilter,
    RadioSquelchSynthesizer,
    AudioDucker,
    AudioRecorder,
    AudioPlayer
)
from src.speech import GroqSTT, EdgeTTSWrapper
from src.engineer import RaceEngineer
from src.input_listener import InputEventListener, resolve_vk_code
from src.proactive_watcher import (
    RadioState,
    RadioCoordinator,
    DriverSafetyGuard,
    ProactiveWatcher,
    ProactiveAlert
)

init(autoreset=True)


# ==============================================================================
# TABBED TERMINAL UI (OPTION B: 5 DEDICATED VIEWS)
# ==============================================================================

class TabbedTerminalUI:
    """
    Renders 5 interactive menu views using ANSI escape formatting and colorama.
    """
    def __init__(self):
        self.active_tab: int = 1

    def switch_tab(self, tab_num: int):
        if 1 <= tab_num <= 5:
            self.active_tab = tab_num

    def set_tab(self, tab_num: int):
        """Alias for switch_tab."""
        self.switch_tab(tab_num)

    def render_tab_view(
        self,
        tab_num: int,
        snap: TelemetrySnapshot,
        coordinator: RadioCoordinator,
        radio_logs: List[dict],
        ducker: Optional[AudioDucker] = None,
        config: Optional[AppConfig] = None
    ) -> str:
        lines = []

        # 1. Top Header Bar
        sim_status = f"{Fore.GREEN}● ACC CONNECTED (LIVE){Style.RESET_ALL}" if snap.is_live else f"{Fore.YELLOW}○ STANDBY / DISCONNECTED{Style.RESET_ALL}"
        lines.append(f"{Fore.CYAN}================================================================================")
        lines.append(f"{Fore.RED}🎧 {Fore.WHITE}{Style.BRIGHT}PITVOICE PRO v1.0{Style.RESET_ALL} | {Fore.YELLOW}{snap.car_model.upper()} @ {snap.track.upper()}{Style.RESET_ALL}   {sim_status}")
        lines.append(f"{Fore.CYAN}================================================================================")

        # 2. Navigation Tab Bar
        tabs_header = []
        tab_names = [
            (1, "Live Dashboard"),
            (2, "Comms History"),
            (3, "Pit Strategy"),
            (4, "Hardware Diagnostics"),
            (5, "Settings")
        ]
        for num, name in tab_names:
            if num == tab_num:
                tabs_header.append(f"{Back.BLUE}{Fore.WHITE}{Style.BRIGHT} [{num}] {name} {Style.RESET_ALL}")
            else:
                tabs_header.append(f"{Fore.LIGHTBLACK_EX}[{num}] {name}{Style.RESET_ALL}")
        lines.append("  " + "  ".join(tabs_header))
        lines.append(f"{Fore.BLACK}{Style.BRIGHT}" + "-" * 80 + f"{Style.RESET_ALL}")

        # 3. Active Tab Content
        if tab_num == 1:
            lines.extend(self._render_tab_1_dashboard(snap, coordinator, ducker))
        elif tab_num == 2:
            lines.extend(self._render_tab_2_comms(radio_logs))
        elif tab_num == 3:
            lines.extend(self._render_tab_3_strategy(snap))
        elif tab_num == 4:
            lines.extend(self._render_tab_4_hardware(ducker))
        elif tab_num == 5:
            lines.extend(self._render_tab_5_settings(config))

        # 4. Global Footer Bar
        lines.append(f"{Fore.BLACK}{Style.BRIGHT}" + "-" * 80 + f"{Style.RESET_ALL}")
        lines.append(
            f"{Fore.YELLOW}[1-5]{Style.RESET_ALL} Tab | "
            f"{Fore.YELLOW}[Space]{Style.RESET_ALL} PTT | "
            f"{Fore.YELLOW}[S]{Style.RESET_ALL} Voice | "
            f"{Fore.YELLOW}[V]{Style.RESET_ALL} Test Audio | "
            f"{Fore.YELLOW}[O]{Style.RESET_ALL} Out Dev | "
            f"{Fore.YELLOW}[B]{Style.RESET_ALL} Bind Wheel | "
            f"{Fore.YELLOW}[T]{Style.RESET_ALL} Dev | "
            f"{Fore.YELLOW}[M]{Style.RESET_ALL} Sim | "
            f"{Fore.YELLOW}[C]{Style.RESET_ALL} Clr | "
            f"{Fore.YELLOW}[L]{Style.RESET_ALL} Lang | "
            f"{Fore.YELLOW}[Q]{Style.RESET_ALL} Quit"
        )
        return "\n".join(lines)

    def _render_tab_1_dashboard(self, snap: TelemetrySnapshot, coordinator: RadioCoordinator, ducker: Optional[AudioDucker]) -> List[str]:
        lines = []
        # Tyre Pressure Colors
        def psi_color(p: float) -> str:
            if 26.8 <= p <= 27.3:
                return Fore.GREEN
            elif p < 26.8:
                return Fore.CYAN
            return Fore.RED

        fl_c, fr_c, rl_c, rr_c = [psi_color(p) for p in snap.tyres_psi]

        lines.append(f"{Fore.CYAN}{Style.BRIGHT}[TYRES & PRESSURES (PSI / °C)]{Style.RESET_ALL}")
        lines.append(f"  Front Left:  {fl_c}{snap.tyres_psi[0]:.1f} PSI{Style.RESET_ALL} ({snap.tyres_temp[0]:.0f}°C)    Front Right: {fr_c}{snap.tyres_psi[1]:.1f} PSI{Style.RESET_ALL} ({snap.tyres_temp[1]:.0f}°C)")
        lines.append(f"  Rear Left:   {rl_c}{snap.tyres_psi[2]:.1f} PSI{Style.RESET_ALL} ({snap.tyres_temp[2]:.0f}°C)    Rear Right:  {rr_c}{snap.tyres_psi[3]:.1f} PSI{Style.RESET_ALL} ({snap.tyres_temp[3]:.0f}°C)")
        lines.append(f"  Brake Discs: FL {snap.brake_temps[0]:.0f}°C | FR {snap.brake_temps[1]:.0f}°C | RL {snap.brake_temps[2]:.0f}°C | RR {snap.brake_temps[3]:.0f}°C")
        lines.append("")

        lines.append(f"{Fore.CYAN}{Style.BRIGHT}[RACE TELEMETRY]{Style.RESET_ALL}")
        lines.append(f"  Speed: {Fore.WHITE}{snap.speed_kmh:.0f} km/h{Style.RESET_ALL} | Gear: {Fore.GREEN}{snap.gear_str}{Style.RESET_ALL} | RPM: {snap.rpm}")
        lines.append(f"  Position: {Fore.YELLOW}P{snap.position}{Style.RESET_ALL} | Completed: {snap.completed_laps}/{snap.total_laps} | Last: {snap.last_lap_time} | Best: {snap.best_lap_time}")
        lines.append(f"  Fuel: {Fore.YELLOW}{snap.fuel_liters:.1f} L{Style.RESET_ALL} (Est: {snap.laps_remaining:.1f} laps remaining @ {snap.fuel_per_lap:.2f} L/lap)")
        lines.append("")

        state_color = {
            RadioState.IDLE: Fore.GREEN,
            RadioState.LISTENING: Fore.YELLOW,
            RadioState.THINKING: Fore.MAGENTA,
            RadioState.SPEAKING: Fore.CYAN,
            RadioState.ALERT_SPEAKING: Fore.RED,
        }.get(coordinator.state, Fore.WHITE)

        duck_str = f"{Fore.GREEN}ON (acc.exe at 35%){Style.RESET_ALL}" if (ducker and ducker.is_ducked) else f"{Fore.LIGHTBLACK_EX}OFF (100%){Style.RESET_ALL}"
        guard_str = f"{Fore.GREEN}SAFE (Straight Line){Style.RESET_ALL}" if snap.is_safe else f"{Fore.YELLOW}HIGH LOAD (Cornering/Braking){Style.RESET_ALL}"

        lines.append(f"{Fore.CYAN}{Style.BRIGHT}[RADIO STATUS & SAFETY GUARD]{Style.RESET_ALL}")
        lines.append(f"  Radio Channel State: {state_color}{Style.BRIGHT}{coordinator.state.value}{Style.RESET_ALL}")
        lines.append(f"  Audio Ducking: {duck_str} | Driver Safety Guard: {guard_str}")
        return lines

    def _render_tab_2_comms(self, radio_logs: List[dict]) -> List[str]:
        lines = []
        lines.append(f"{Fore.CYAN}{Style.BRIGHT}[COMMS HISTORY & RECENT RADIO LOG]{Style.RESET_ALL}")
        if not radio_logs:
            lines.append(f"  {Fore.LIGHTBLACK_EX}No radio transmissions recorded yet in this session.{Style.RESET_ALL}")
            return lines

        for log in radio_logs[-8:]:  # Show last 8 messages
            ts = log.get("timestamp", "")
            sender = log.get("sender", "")
            text = log.get("text", "")
            stats = log.get("stats", {})

            if sender == "Driver":
                lines.append(f"  {Fore.YELLOW}[{ts}] Driver (PTT):{Style.RESET_ALL} \"{text}\"")
            elif sender == "Alert":
                lines.append(f"  {Fore.RED}{Style.BRIGHT}[{ts}] ⚠️ PROACTIVE ALERT:{Style.RESET_ALL} \"{text}\"")
            else:
                route_badge = f"{Fore.GREEN}[FAST PATH 0ms]{Style.RESET_ALL}" if stats.get("route") == "local_fast_path" else f"{Fore.MAGENTA}[GROQ 70B]{Style.RESET_ALL}"
                latency = f"({stats.get('latency_ms', 0)} ms)" if "latency_ms" in stats else ""
                lines.append(f"  {Fore.CYAN}[{ts}] Engineer {route_badge}:{Style.RESET_ALL} \"{text}\" {Fore.LIGHTBLACK_EX}{latency}{Style.RESET_ALL}")
        return lines

    def _render_tab_3_strategy(self, snap: TelemetrySnapshot) -> List[str]:
        lines = []
        lines.append(f"{Fore.CYAN}{Style.BRIGHT}[PIT STRATEGY & FUEL ADVISOR]{Style.RESET_ALL}")
        lines.append(f"  Current Fuel Load:     {Fore.YELLOW}{snap.fuel_liters:.1f} Liters{Style.RESET_ALL}")
        lines.append(f"  Consumption Rate:      {snap.fuel_per_lap:.2f} Liters / Lap")
        lines.append(f"  Stint Autonomy:        {Fore.GREEN}{snap.laps_remaining:.1f} Laps{Style.RESET_ALL}")
        lines.append("")
        lines.append(f"{Fore.CYAN}{Style.BRIGHT}[PIT WINDOW STATUS]{Style.RESET_ALL}")
        pw_color = Fore.GREEN if snap.pit_window_status == "OPEN" else Fore.YELLOW
        lines.append(f"  Pit Window State:      {pw_color}{snap.pit_window_status}{Style.RESET_ALL}")
        lines.append(f"  Recommended Stop:      Lap {snap.completed_laps + int(snap.laps_remaining - 1)}")
        return lines

    def _render_tab_4_hardware(self, ducker: Optional[AudioDucker]) -> List[str]:
        lines = []
        lines.append(f"{Fore.CYAN}{Style.BRIGHT}[HARDWARE & CONTROLLER DIAGNOSTICS]{Style.RESET_ALL}")
        lines.append("  PTT Input Engine:      Pygame Background Thread (Active)")
        lines.append(f"  Configured Key:        Spacebar (Keyboard Fallback) & Wheel Button")
        lines.append("")
        lines.append(f"{Fore.CYAN}{Style.BRIGHT}[AUDIO & DUCKING SUBSYSTEM]{Style.RESET_ALL}")
        lines.append("  Microphone Capture:    In-Memory RAM Buffer (16 kHz, 16-bit Mono)")
        lines.append("  Speech Synthesizer:    Edge-TTS Streaming -> miniaudio Float32 (24 kHz)")
        lines.append("  Radio DSP Filter:      4th-order SOS Butterworth (300 - 3400 Hz) + Tanh Saturation")
        duck_proc = ducker.config.target_process if ducker else "acc.exe"
        lines.append(f"  Windows Audio Ducking: Targeting '{duck_proc}' via WASAPI / pycaw")
        return lines

    def _render_tab_5_settings(self, config: Optional[AppConfig] = None) -> List[str]:
        lines = []
        lines.append(f"{Fore.CYAN}{Style.BRIGHT}[SETTINGS & RUNTIME CONFIGURATION]{Style.RESET_ALL}")
        lang_str = "Bahasa Indonesia ('id')" if (config and config.app.language == "id") else "English ('en')"
        lines.append(f"  Current Language:      {Fore.GREEN}{lang_str}{Style.RESET_ALL} [Press {Fore.YELLOW}L{Style.RESET_ALL} to toggle]")
        stt_m = config.ai.groq_stt_model if config else "whisper-large-v3-turbo"
        llm_m = config.ai.groq_llm_model if config else "qwen/qwen3.8-27b"
        voice_curr = config.ai.tts_voice_en if config else "en-GB-RyanNeural"
        lines.append(f"  Race Engineer Voice:   {Fore.CYAN}{voice_curr}{Style.RESET_ALL} (Tekan {Fore.YELLOW}[S]{Style.RESET_ALL} untuk ganti suara)")
        lines.append(f"  Groq Models:           STT: {stt_m} | LLM: {Fore.CYAN}{llm_m}{Style.RESET_ALL}")
        lines.append("  Driver Safety Guard:   Brake: >40% | Lateral G: >1.2G | Straight Hold: 500ms")
        lines.append("  Audio Ducking Level:   35% (Ramping: 80ms down / 150ms up)")
        out_dev = config.audio.output_device_index if config else None
        lines.append(f"  Audio Output Device:   [{out_dev if out_dev is not None else 'Default Windows Audio'}] (Tekan {Fore.YELLOW}[O]{Style.RESET_ALL} untuk ganti)")
        lines.append("")

        lines.append(f"{Fore.CYAN}{Style.BRIGHT}[CONTROLLER & RADIO PTT SETTINGS]{Style.RESET_ALL}")
        from src.input_listener import enumerate_devices
        devices = enumerate_devices()
        dev_idx = config.input.device_index if config else 0
        btn_idx = config.input.ptt_button_index if config else 2
        mode_str = config.input.mode if config else "single"

        if devices:
            dev_name = devices[dev_idx]["name"] if dev_idx < len(devices) else f"Device {dev_idx}"
            lines.append(f"  Active Controller:     {Fore.GREEN}[{dev_idx}] {dev_name}{Style.RESET_ALL} ({len(devices)} device(s) detected)")
        else:
            lines.append(f"  Active Controller:     {Fore.YELLOW}No physical controller detected (Keyboard Fallback Active){Style.RESET_ALL}")

        lines.append(f"  Radio PTT Mode:        {Fore.YELLOW}{mode_str.upper()}{Style.RESET_ALL} (Target Button Index: {Fore.GREEN}{btn_idx}{Style.RESET_ALL} | Backend: {config.input.backend.upper() if config else 'AUTO'})")
        vk_hex = f"0x{config.input.keyboard_fallback_vk:02X}" if config else "0x20"
        lines.append(f"  Keyboard Fallback:     [{config.input.keyboard_ptt_key.upper() if config else 'SPACE'}] (VK: {vk_hex}, Active)")
        lines.append(f"  Audio & PTT Actions:   {Fore.YELLOW}[S]{Style.RESET_ALL} Ganti Suara | {Fore.YELLOW}[V]{Style.RESET_ALL} Test Suara Radio | {Fore.YELLOW}[B]{Style.RESET_ALL} Assign Tombol PTT | {Fore.YELLOW}[O]{Style.RESET_ALL} Ganti Audio Out")
        return lines


# ==============================================================================
# PITVOICE PRO MASTER ORCHESTRATOR
# ==============================================================================

class PitVoiceApp:
    """
    Central application orchestrator coordinating telemetry, input, audio, AI, and UI.
    """
    def __init__(self, config: Optional[AppConfig] = None, headless: bool = False):
        self.config = config or load_config()
        self.headless = headless

        # Subsystems
        self.coordinator = RadioCoordinator()
        self.telemetry_provider: BaseTelemetryProvider = create_telemetry_provider(self.config)
        self.ducker = AudioDucker(self.config.ducking)
        self.dsp = RadioDSPFilter(
            bandpass_low=self.config.dsp.bandpass_low_hz,
            bandpass_high=self.config.dsp.bandpass_high_hz,
            saturation_gain=self.config.dsp.saturation_gain,
            static_gain=self.config.dsp.radio_static_gain if self.config.dsp.enabled else 0.0
        )
        self.squelch = RadioSquelchSynthesizer()
        self.recorder = AudioRecorder(self.config.audio)
        self.player = AudioPlayer(self.config.audio.output_device_index)
        self.stt = GroqSTT(self.config.ai)
        self.tts = EdgeTTSWrapper(self.config.audio.playback_sample_rate)
        self.engineer = RaceEngineer(self.config)
        self.safety_guard = DriverSafetyGuard(self.config.safety_guard)
        self.watcher = ProactiveWatcher(self.config.proactive_watcher)
        self.ui = TabbedTerminalUI()

        # State
        self.latest_snapshot: TelemetrySnapshot = TelemetrySnapshot()
        self.radio_logs: List[dict] = []
        self._is_running = False
        self._threads: List[threading.Thread] = []

        # Wire input listener
        self.input_listener = InputEventListener(
            config=self.config.input,
            on_ptt_pressed=self.on_ptt_pressed,
            on_ptt_released=self.on_ptt_released,
            on_ptt_cancelled=self.on_ptt_cancelled,
            auto_start=False
        )

    @property
    def is_running(self) -> bool:
        return self._is_running

    def on_ptt_pressed(self):
        """Driver pushed PTT button -> Instant preemption & begin recording."""
        self.coordinator.preempt_to_listening()
        self.player.stop()
        self.ducker.duck()
        self.recorder.start_recording()

    def on_ptt_cancelled(self):
        """Driver cancelled PTT before long-press threshold -> Cleanly reset."""
        self.coordinator.transition_to(RadioState.IDLE)
        self.recorder.stop_recording()
        self.recorder.clear()
        self.ducker.restore()

    def on_ptt_released(self):
        """Driver released PTT button -> Transition to THINKING & process speech in worker thread."""
        self.coordinator.transition_to(RadioState.THINKING)
        self.recorder.stop_recording()
        wav_buf, duration_s = self.recorder.get_recorded_wav()
        self.recorder.clear()

        # Dispatch async worker so input thread never blocks
        worker = threading.Thread(target=self._process_speech_pipeline, args=(wav_buf, duration_s), daemon=True)
        worker.start()

    def _process_speech_pipeline(self, wav_buf, duration_s: float):
        try:
            # 1. Transcribe speech via Groq Whisper
            driver_query = self.stt.transcribe_audio_buffer(wav_buf, duration_s=duration_s)
            if not driver_query.strip():
                # Short audio or silence -> return to IDLE and restore ducking
                self._add_log("System", f"Audio tidak terdeteksi atau durasi terlalu singkat ({duration_s:.1f}s). Tahan tombol PTT saat Anda berbicara.")
                self.coordinator.transition_to(RadioState.IDLE)
                self.ducker.restore()
                return

            self._add_log("Driver", driver_query)

            # 2. Hybrid Query Router / Reasoning Engine
            response_text, is_local, stats = self.engineer.process_query(driver_query, self.latest_snapshot)
            self._add_log("Engineer", response_text, stats)

            # 3. Speech Synthesis & Playback
            self.coordinator.transition_to(RadioState.SPEAKING)
            self._synthesize_and_play(response_text)
        except Exception as e:
            self._add_log("System", f"Error pada pipeline audio: {e}")
        finally:
            self.coordinator.transition_to(RadioState.IDLE)
            self.ducker.restore()

    def _synthesize_and_play(self, text: str):
        """Synthesizes text, applies radio DSP filter and squelch beeps, and plays to headset."""
        voice = self.config.ai.tts_voice_id if self.config.app.language == "id" else self.config.ai.tts_voice_en
        sr = self.config.audio.playback_sample_rate

        # Run async synthesis safely
        try:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            pcm, sample_rate = loop.run_until_complete(self.tts.synthesize_to_pcm(text, voice=voice))
            loop.close()
        except Exception:
            pcm = np.zeros(0, dtype=np.float32)
            sample_rate = sr

        if len(pcm) == 0:
            return

        # Apply Radio DSP (Bandpass + Tanh Saturation)
        if self.config.dsp.enabled:
            filtered_pcm = self.dsp.apply(pcm, sample_rate)
            if self.config.dsp.mic_clicks_enabled:
                lead = self.squelch.generate_lead_click(sample_rate)
                tail = self.squelch.generate_tail_click(sample_rate)
                final_pcm = np.concatenate([lead, filtered_pcm, tail])
            else:
                final_pcm = filtered_pcm
        else:
            final_pcm = pcm

        # Play audio (blocking so ducking holds for full sentence)
        self.player.play(final_pcm, sample_rate, blocking=True)

    def _add_log(self, sender: str, text: str, stats: Optional[dict] = None):
        self.radio_logs.append({
            "timestamp": time.strftime("%H:%M:%S"),
            "sender": sender,
            "text": text,
            "stats": stats or {}
        })
        if len(self.radio_logs) > 50:
            self.radio_logs.pop(0)

    def start(self):
        """Starts all background worker threads."""
        self._is_running = True
        self.recorder.start_stream()
        self.input_listener.start()

        # Thread 1: High-frequency telemetry polling (30 Hz)
        t_telemetry = threading.Thread(target=self._telemetry_poll_loop, daemon=True)
        t_telemetry.start()
        self._threads.append(t_telemetry)

        # Thread 2: Proactive watcher evaluation loop (2 Hz)
        t_watcher = threading.Thread(target=self._proactive_watcher_loop, daemon=True)
        t_watcher.start()
        self._threads.append(t_watcher)

    def stop(self):
        self._is_running = False
        self.input_listener.stop()
        self.recorder.stop_stream()
        self.player.stop()
        self.ducker.restore()
        self.telemetry_provider.close()

    def manual_set_ptt_button(self):
        """Allows user to manually type in the desired button index."""
        from src.config import save_config
        sys.stdout.write("\033[H\033[J")
        print(f"\n{Fore.CYAN}==============================================================")
        print(f"{Fore.YELLOW}  🔢 INPUT MANUAL NOMOR TOMBOL RADIO PTT")
        print(f"{Fore.WHITE}  Tombol aktif saat ini: Index {self.config.input.ptt_button_index}")
        print(f"{Fore.CYAN}=============================================================={Style.RESET_ALL}\n")
        print("Panduan nomor tombol controller & setir umum:")
        print("  0: A / Cross / Tombol 1")
        print("  1: B / Circle / Tombol 2")
        print("  2: X / Square / Tombol 3 (Default)")
        print("  3: Y / Triangle / Tombol 4")
        print("  4: L1 / Left Paddle / Shifter Kiri")
        print("  5: R1 / Right Paddle / Shifter Kanan")
        print("  6: Select / View / Back")
        print("  7: Start / Menu / Options")
        print("  8-31: Tombol wajah setir, rotary dial, atau tombol custom lainnya\n")

        try:
            val = input(f"Ketik nomor tombol yang Anda inginkan (0-31) [default {self.config.input.ptt_button_index}]: ").strip()
            if val.isdigit():
                btn = int(val)
                self.config.input.ptt_button_index = btn
                save_config(self.config)
                self.input_listener.config.ptt_button_index = btn
                print(f"\n{Fore.GREEN}✅ BERHASIL! Tombol Radio PTT diubah ke Index {btn}.{Style.RESET_ALL}")
                print(f"{Fore.GREEN}💾 Pengaturan otomatis disimpan ke config.yaml!{Style.RESET_ALL}\n")
            else:
                print(f"\n{Fore.YELLOW}Input dibatalkan atau bukan angka.{Style.RESET_ALL}\n")
        except Exception:
            pass
        time.sleep(1.8)

    def bind_controller_button(self):
        """
        Enters hardware input listening mode.
        Waits for the driver to press ANY desired button on their wheel, gamepad, or keyboard key.
        """
        from src.input_listener import capture_any_hardware_input
        from src.config import save_config

        sys.stdout.write("\033[H\033[J")
        print(f"\n{Fore.CYAN}==============================================================")
        print(f"{Fore.YELLOW}  🎮 MODE PENETAPAN TOMBOL RADIO PTT LANGSUNG")
        print(f"{Fore.WHITE}  Silakan tekan tombol apa saja yang Anda inginkan sekarang:")
        print(f"  • Tombol pada setir balap (paddle / thumb button / dial)")
        print(f"  • Tombol pada controller gamepad (A, B, X, Y, L1, R1)")
        print(f"  • Atau tombol keyboard apa saja (Space, V, CapsLock, dll)")
        print(f"  (Tekan ESC untuk membatalkan)")
        print(f"{Fore.CYAN}=============================================================={Style.RESET_ALL}\n")
        print(f"{Fore.YELLOW}Menunggu input tombol fisik... [15 detik]{Style.RESET_ALL}\n")

        res = capture_any_hardware_input(timeout_s=15.0)
        if res:
            if res["source"] == "wheel":
                btn = res["button_index"]
                dev_idx = res["device_index"]
                dev_name = res["device_name"]
                self.config.input.device_index = dev_idx
                self.config.input.ptt_button_index = btn
                save_config(self.config)
                self.input_listener.config.device_index = dev_idx
                self.input_listener.config.ptt_button_index = btn
                print(f"{Fore.GREEN}✅ BERHASIL DITETAPKAN!{Style.RESET_ALL}")
                print(f"  Perangkat: {Fore.CYAN}{dev_name}{Style.RESET_ALL}")
                print(f"  Tombol:    {Fore.YELLOW}Button Index {btn}{Style.RESET_ALL}")
                print(f"{Fore.GREEN}💾 Pengaturan otomatis disimpan ke config.yaml!{Style.RESET_ALL}\n")
            elif res["source"] == "keyboard":
                key = res["key"]
                vk_code = resolve_vk_code(key)
                self.config.input.keyboard_fallback_enabled = True
                self.config.input.keyboard_ptt_key = key
                self.config.input.keyboard_fallback_vk = vk_code
                save_config(self.config)
                self.input_listener.config.keyboard_ptt_key = key
                self.input_listener.config.keyboard_fallback_vk = vk_code
                print(f"{Fore.GREEN}✅ BERHASIL DITETAPKAN!{Style.RESET_ALL}")
                print(f"  Perangkat: {Fore.CYAN}Keyboard{Style.RESET_ALL}")
                print(f"  Tombol:    {Fore.YELLOW}Tombol '{key.upper()}'{Style.RESET_ALL}")
                print(f"{Fore.GREEN}💾 Pengaturan otomatis disimpan ke config.yaml!{Style.RESET_ALL}\n")
        else:
            print(f"{Fore.YELLOW}⚠️ Dibatalkan atau waktu tunggu habis tanpa input tombol.{Style.RESET_ALL}\n")
        time.sleep(2.5)

    def cycle_controller_device(self):
        """Cycles active controller index between connected devices."""
        from src.input_listener import enumerate_devices
        from src.config import save_config
        devices = enumerate_devices()
        if devices:
            self.config.input.device_index = (self.config.input.device_index + 1) % len(devices)
            save_config(self.config)
            self.input_listener.stop()
            self.input_listener.config.device_index = self.config.input.device_index
            self.input_listener.start()

    def cycle_tts_voice(self):
        """Cycles between curated race engineer voices."""
        from src.config import save_config
        voices = [
            ("en-GB-RyanNeural", "Ryan (British Male - Bono/GP Style)"),
            ("en-GB-ThomasNeural", "Thomas (British Male - McLaren/Aston GT3 Style)"),
            ("en-US-ChristopherNeural", "Christopher (American Male - IMSA Crew Chief Style)"),
            ("en-US-BrianNeural", "Brian (American Male - Deep Baritone Radio)"),
        ]
        curr = self.config.ai.tts_voice_en
        curr_idx = 0
        for i, (vid, _) in enumerate(voices):
            if vid == curr:
                curr_idx = i
                break
        next_idx = (curr_idx + 1) % len(voices)
        new_voice, label = voices[next_idx]
        self.config.ai.tts_voice_en = new_voice
        self.config.ai.tts_voice_id = new_voice
        save_config(self.config)
        self._add_log("System", f"Suara Race Engineer diubah ke: {label}")
        
        # Audio confirmation using the newly selected voice
        v_name = new_voice.split("-")[2].replace("Neural", "")
        confirm_msg = f"Radio check. Voice updated to {v_name}, loud and clear."
        self.coordinator.transition_to(RadioState.SPEAKING)
        try:
            self._synthesize_and_play(confirm_msg)
        finally:
            self.coordinator.transition_to(RadioState.IDLE)

    def test_voice_audio(self):
        """Generates and plays a test radio transmission so the driver can verify speakers/headphones."""
        msg = "Radio check, pit to car. Race engineer audio loud and clear, copy."
        self._add_log("Engineer", msg, {"route": "audio_test_check"})
        self.coordinator.transition_to(RadioState.SPEAKING)
        try:
            self._synthesize_and_play(msg)
        finally:
            self.coordinator.transition_to(RadioState.IDLE)

    def cycle_audio_output_device(self):
        """Cycles through available Windows audio output devices."""
        import sounddevice as sd
        from src.config import save_config
        try:
            all_devices = sd.query_devices()
            out_devices = [i for i, d in enumerate(all_devices) if d.get("max_output_channels", 0) > 0]
            if not out_devices:
                return
            curr = self.config.audio.output_device_index
            if curr is None or curr not in out_devices:
                next_dev = out_devices[0]
            else:
                next_idx = (out_devices.index(curr) + 1) % len(out_devices)
                next_dev = out_devices[next_idx]
            self.config.audio.output_device_index = next_dev
            save_config(self.config)
            self.player = AudioPlayer(output_device=next_dev)
            dev_name = all_devices[next_dev]["name"]
            self._add_log("System", f"Output audio diubah ke: [{next_dev}] {dev_name}")
        except Exception as e:
            self._add_log("System", f"Gagal mengubah output audio: {e}")

    def _telemetry_poll_loop(self):
        sleep_interval = 1.0 / max(1, self.config.telemetry.poll_rate_hz)
        last_in_pit = False
        last_track = ""
        while self._is_running:
            snap = self.telemetry_provider.get_snapshot()
            self.latest_snapshot = snap
            if (snap.is_in_pit and not last_in_pit) or (snap.track and snap.track != last_track and last_track != ""):
                self.engineer.memory.flush()
            last_in_pit = snap.is_in_pit
            last_track = snap.track
            time.sleep(sleep_interval)

    def _proactive_watcher_loop(self):
        while self._is_running:
            time.sleep(0.5)
            # Evaluate only when radio is IDLE and car is safe on straightaway
            if self.coordinator.is_idle and self.safety_guard.is_safe(self.latest_snapshot):
                alert = self.watcher.evaluate_telemetry(self.latest_snapshot, language=self.config.app.language)
                if alert:
                    self.coordinator.transition_to(RadioState.ALERT_SPEAKING)
                    self.ducker.duck()
                    self._add_log("Alert", alert.message_text)
                    try:
                        self._synthesize_and_play(alert.message_text)
                    finally:
                        self.coordinator.transition_to(RadioState.IDLE)
                        self.ducker.restore()


def main():
    """Application CLI Entry Point."""
    config = load_config("config.yaml")
    app = PitVoiceApp(config=config, headless=False)
    app.start()

    try:
        import msvcrt
        has_msvcrt = True
    except ImportError:
        has_msvcrt = False

    print(f"\n{Fore.GREEN}Starting PitVoice Pro...{Style.RESET_ALL}\n")
    try:
        while True:
            # Non-blocking keyboard input polling on Windows
            if has_msvcrt and msvcrt.kbhit():
                ch = msvcrt.getwch().lower()
                if ch in ("1", "2", "3", "4", "5"):
                    app.ui.switch_tab(int(ch))
                elif ch == "s":
                    app.cycle_tts_voice()
                elif ch == "v":
                    app.test_voice_audio()
                elif ch == "o":
                    app.cycle_audio_output_device()
                elif ch == "p":
                    app.manual_set_ptt_button()
                elif ch == "b":
                    app.bind_controller_button()
                elif ch == "t":
                    app.cycle_controller_device()
                elif ch == "m":
                    app.config.telemetry.use_mock = not app.config.telemetry.use_mock
                    app.telemetry_provider.close()
                    app.telemetry_provider = create_telemetry_provider(app.config)
                elif ch == "c":
                    app.radio_logs.clear()
                elif ch == "l":
                    app.config.app.language = "en" if app.config.app.language == "id" else "id"
                elif ch == "q":
                    break

            # Clear screen ANSI escape
            sys.stdout.write("\033[H\033[J")
            rendered = app.ui.render_tab_view(
                tab_num=app.ui.active_tab,
                snap=app.latest_snapshot,
                coordinator=app.coordinator,
                radio_logs=app.radio_logs,
                ducker=app.ducker,
                config=app.config
            )
            print(rendered)
            time.sleep(0.15)
    except KeyboardInterrupt:
        print(f"\n{Fore.YELLOW}Shutting down PitVoice Pro...{Style.RESET_ALL}")
    finally:
        app.stop()


if __name__ == "__main__":
    main()
