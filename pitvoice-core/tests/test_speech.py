import pytest
import io
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.speech import GroqSTT, EdgeTTSWrapper
from src.config import AIConfig

def test_groq_stt_short_duration_rejection():
    cfg = AIConfig(groq_api_key="mock_key")
    stt = GroqSTT(cfg)
    
    # 0.2s duration (under 0.4s threshold)
    buf = io.BytesIO(b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80>\x00\x00\x00}\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00")
    result = stt.transcribe_audio_buffer(buf, duration_s=0.2)
    assert result == ""

def test_groq_stt_mocked_transcription():
    cfg = AIConfig(groq_api_key="mock_key", groq_stt_model="whisper-large-v3-turbo")
    stt = GroqSTT(cfg)
    
    # Mock groq client
    mock_client = MagicMock()
    mock_transcription = MagicMock()
    mock_transcription.text = "How are my tyre pressures?"
    mock_client.audio.transcriptions.create.return_value = mock_transcription
    stt._client = mock_client
    
    buf = io.BytesIO(b"RIFF dummy wav data")
    text = stt.transcribe_audio_buffer(buf, duration_s=1.5)
    assert text == "How are my tyre pressures?"
    assert mock_client.audio.transcriptions.create.called

@pytest.mark.asyncio
async def test_edge_tts_empty_text():
    tts = EdgeTTSWrapper()
    pcm, sr = await tts.synthesize_to_pcm("", voice="en-GB-RyanNeural")
    assert isinstance(pcm, np.ndarray)
    assert len(pcm) == 0
    assert sr == 24000

@pytest.mark.asyncio
async def test_edge_tts_miniaudio_decoding():
    tts = EdgeTTSWrapper()
    # Test miniaudio decoding helper with synthetic MP3 bytes or mock
    # Generate 100ms sine wave, write to wav, verify decoding pipeline
    t = np.linspace(0, 0.1, 2400, endpoint=False).astype(np.float32)
    mock_pcm = np.sin(2 * np.pi * 440 * t)
    
    with patch.object(tts, "_stream_edge_tts_mp3", return_value=b"mock_mp3"):
        with patch("miniaudio.decode") as mock_decode:
            mock_decoded_obj = MagicMock()
            mock_decoded_obj.samples = mock_pcm.tobytes()
            mock_decoded_obj.sample_rate = 24000
            mock_decoded_obj.num_channels = 1
            mock_decode.return_value = mock_decoded_obj
            
            pcm, sr = await tts.synthesize_to_pcm("Hello", voice="en-GB-RyanNeural")
            assert sr == 24000
            assert len(pcm) > 0
            assert isinstance(pcm, np.ndarray)


@pytest.mark.asyncio
async def test_cloud_streaming_multi_sentence_tts():
    from src.speech import EdgeTTSWrapper

    tts = EdgeTTSWrapper(target_sample_rate=24000)
    t = np.linspace(0, 0.08, 1920, endpoint=False).astype(np.float32)
    mock_pcm = np.sin(2 * np.pi * 440 * t)
    seen_sentences = []

    async def _fake_mp3(sentence, voice, rate="+0%", timeout_s=8.0):
        seen_sentences.append(sentence)
        return b"mock_mp3_chunk"

    with patch.object(tts, "_stream_edge_tts_mp3", side_effect=_fake_mp3):
        with patch("miniaudio.decode") as mock_decode:
            mock_decoded_obj = MagicMock()
            mock_decoded_obj.samples = mock_pcm.tobytes()
            mock_decoded_obj.sample_rate = 24000
            mock_decoded_obj.num_channels = 1
            mock_decode.return_value = mock_decoded_obj

            chunks = []
            async for pcm, sr in tts.stream_pcm_sentences(
                "Copy that Zidane. All four tyre pressures are right in the window.",
                voice="en-GB-RyanNeural",
            ):
                chunks.append((pcm, sr))

    assert len(chunks) == 2
    assert len(seen_sentences) == 2
    assert all(sr == 24000 and len(pcm) > 0 for pcm, sr in chunks)


@pytest.mark.asyncio
async def test_dual_tts_fallback_for_indonesian_and_missing_local(tmp_path):
    from src.speech import DualTTSEngine

    dual = DualTTSEngine(target_sample_rate=24000, model_dir=tmp_path / "kokoro")
    mock_cloud_pcm = np.ones(1200, dtype=np.float32) * 0.25

    with patch.object(dual.cloud, "synthesize_to_pcm", return_value=(mock_cloud_pcm, 24000)) as cloud_mock:
        # 1. Language == "id" ALWAYS uses cloud even if user selected "local"
        with patch.object(dual.local, "is_ready", return_value=True):
            pcm, sr, used = await dual.synthesize_to_pcm(
                "Sisa bensin delapan belas liter.",
                engine_pref="local",
                cloud_voice="id-ID-ArdiNeural",
                local_voice="bm_george",
                language="id",
            )
            assert used == "cloud"
            assert sr == 24000
            assert len(pcm) == 1200

        # 2. English + engine="local" when model files are missing -> silent Cloud Edge-TTS fallback
        pcm2, sr2, used2 = await dual.synthesize_to_pcm(
            "Copy, tyres look strong.",
            engine_pref="local",
            cloud_voice="en-GB-RyanNeural",
            local_voice="bm_george",
            language="en",
        )
        assert used2 == "cloud"
        assert sr2 == 24000
        assert cloud_mock.call_count == 2

    # 3. English + engine="local" when ready -> routes cleanly to local Kokoro engine
    with patch.object(dual.local, "is_ready", return_value=True):
        with patch.object(dual.local, "synthesize_to_pcm", return_value=(np.ones(800, dtype=np.float32) * 0.1, 24000)):
            pcm3, sr3, used3 = await dual.synthesize_to_pcm(
                "Box this lap.",
                engine_pref="local",
                cloud_voice="en-GB-RyanNeural",
                local_voice="bm_george",
                language="en",
            )
            assert used3 == "local"
            assert len(pcm3) == 800

    status = dual.local.get_status()
    assert status["available"] is False
    assert status["downloading"] is False
    assert any(v["id"] == "bm_george" for v in status["voices"])
    dual.local.unload()


def test_audio_trim_silence_shrinks_quiet_padding():
    from src.audio_io import encode_pcm16_wav_bytes, trim_silence_pcm

    sr = 16000
    silence = np.zeros(sr, dtype=np.float32)  # 1.0s dead silence
    voice_burst = (0.3 * np.sin(2 * np.pi * 500 * np.linspace(0, 0.5, int(sr * 0.5)))).astype(np.float32)
    raw = np.concatenate([silence, voice_burst, silence])
    trimmed = trim_silence_pcm(raw, sample_rate=sr, pad_ms=50.0)
    assert len(trimmed) < len(raw) * 0.5
    buf, dur = encode_pcm16_wav_bytes(raw, sample_rate=sr, trim_silence=True)
    assert buf.getvalue()[:4] == b"RIFF"
    assert 0.5 <= dur <= 0.8


def _write_mock_npz_voices(voices_path: Path, voice_ids) -> None:
    tmp_npz = voices_path.with_suffix(".tmp.npz")
    arrays = {vid: np.full((8, 1, 4), float(idx + 1), dtype=np.float32) for idx, vid in enumerate(voice_ids)}
    np.savez(str(tmp_npz), **arrays)
    tmp_npz.replace(voices_path)


@pytest.mark.asyncio
async def test_local_kokoro_synthesis_passes_exact_voice_and_logs(tmp_path, caplog):
    import logging
    from src.speech import DualTTSEngine

    kokoro_dir = tmp_path / "kokoro"
    kokoro_dir.mkdir(parents=True, exist_ok=True)
    (kokoro_dir / "kokoro-v1.0.int8.onnx").write_bytes(b"fake-onnx")
    _write_mock_npz_voices(
        kokoro_dir / "voices-v1.0.bin",
        ["bm_george", "bm_daniel", "bm_lewis", "am_michael", "af_heart"],
    )

    dual = DualTTSEngine(target_sample_rate=24000, model_dir=kokoro_dir)
    create_calls = []

    fake_kokoro = MagicMock()
    fake_kokoro.get_voices.return_value = ["bm_george", "bm_daniel", "bm_lewis", "am_michael", "af_heart"]

    def _fake_create(text, voice, speed=1.0, lang="en-gb"):
        create_calls.append((voice, speed, lang, text))
        freq = 300.0 + (len(create_calls) * 80.0)
        pcm = (0.2 * np.sin(2 * np.pi * freq * np.linspace(0, 0.05, 1200, endpoint=False))).astype(np.float32)
        return pcm, 24000

    fake_kokoro.create.side_effect = _fake_create

    caplog.set_level(logging.INFO, logger="raceeng.speech")
    with patch.object(dual.local, "deps_available", return_value=True), \
         patch.object(dual.local, "_load_kokoro_unlocked", return_value=fake_kokoro), \
         patch.object(dual.cloud, "synthesize_to_pcm", side_effect=AssertionError("Cloud should not be called")):
        for expected_voice, expected_lang in (
            ("bm_george", "en-gb"),
            ("bm_daniel", "en-gb"),
            ("am_michael", "en-us"),
            ("af_heart", "en-us"),
        ):
            pcm, sr, used = await dual.synthesize_to_pcm(
                "Tyres are right in the window.",
                engine_pref="local",
                cloud_voice="en-GB-RyanNeural",
                local_voice=expected_voice,
                language="en",
                speaking_speed=1.08,
            )
            assert used == "local"
            assert sr == 24000
            assert len(pcm) == 1200
            assert create_calls[-1] == (expected_voice, 1.08, expected_lang, "Tyres are right in the window.")
            assert f"[TTS-LOCAL] Synthesizing voice='{expected_voice}' speed=1.08" in caplog.text

        # Never forward a Cloud voice ID into kokoro.create(...)
        dual.local._synthesize_sync("Radio check.", voice="en-GB-RyanNeural", speaking_speed=1.0)
        assert create_calls[-1][0] == "bm_george"
        assert "Non-Kokoro or unsupported voice 'en-GB-RyanNeural'" in caplog.text


def test_local_kokoro_validates_voices_bin_keys_and_logs_missing(tmp_path, caplog):
    import logging
    from src.speech import LocalKokoroTTS

    kokoro_dir = tmp_path / "kokoro_partial"
    kokoro_dir.mkdir(parents=True, exist_ok=True)
    (kokoro_dir / "kokoro-v1.0.int8.onnx").write_bytes(b"fake-onnx")
    _write_mock_npz_voices(kokoro_dir / "voices-v1.0.bin", ["bm_george", "bm_daniel", "af_heart"])

    local = LocalKokoroTTS(model_dir=kokoro_dir)
    caplog.set_level(logging.WARNING, logger="raceeng.speech")
    with patch.object(local, "deps_available", return_value=True):
        st = local.get_status()

    assert st["valid_voices"] == ["bm_george", "bm_daniel", "af_heart"]
    assert st["missing_voices"] == ["bm_lewis", "am_michael"]
    assert [v["id"] for v in st["voices"]] == ["bm_george", "bm_daniel", "af_heart"]
    assert "bm_lewis" in caplog.text
    assert "am_michael" in caplog.text


def test_local_kokoro_grace_period_unload_and_prewarm_locking(tmp_path):
    import time
    from src.speech import LocalKokoroTTS

    kokoro_dir = tmp_path / "kokoro_lifecycle"
    kokoro_dir.mkdir(parents=True, exist_ok=True)
    (kokoro_dir / "kokoro-v1.0.int8.onnx").write_bytes(b"fake-onnx")
    _write_mock_npz_voices(kokoro_dir / "voices-v1.0.bin", ["bm_george", "bm_daniel"])

    local = LocalKokoroTTS(model_dir=kokoro_dir, idle_unload_delay_s=0.12)
    load_count = 0
    fake_kokoro = MagicMock()
    fake_kokoro.get_voices.return_value = ["bm_george", "bm_daniel"]
    fake_pcm = (0.2 * np.ones(800, dtype=np.float32))
    fake_kokoro.create.return_value = (fake_pcm, 24000)

    def _slow_load():
        nonlocal load_count
        if local._kokoro is not None:
            return local._kokoro
        time.sleep(0.08)
        load_count += 1
        local._kokoro = fake_kokoro
        return fake_kokoro

    try:
        with patch.object(local, "deps_available", return_value=True), \
             patch.object(local, "_load_kokoro_unlocked", side_effect=_slow_load):
            # 1. Background prewarm returns immediately & shares _kokoro_lock with concurrent synthesis
            t0 = time.perf_counter()
            th = local.prewarm_local_async()
            assert (time.perf_counter() - t0) < 0.05
            assert th is not None

            pcm, sr = local._synthesize_sync("Box now", voice="bm_daniel", speaking_speed=1.05)
            th.join(timeout=2.0)
            assert sr == 24000 and len(pcm) == 800
            assert load_count == 1
            assert local._kokoro is fake_kokoro

            # 2. Schedule delayed unload, then cancel within grace period -> stays loaded
            local.schedule_idle_unload(delay_s=0.15)
            time.sleep(0.03)
            assert local.cancel_idle_unload() is True
            time.sleep(0.18)
            assert local._kokoro is fake_kokoro
            assert load_count == 1

            # 3. Allow idle grace timer to expire continuously -> unloads cleanly from RAM
            local.schedule_idle_unload(delay_s=0.05)
            deadline = time.perf_counter() + 1.5
            while local._kokoro is not None and time.perf_counter() < deadline:
                time.sleep(0.02)
            assert local._kokoro is None
    finally:
        local.cancel_idle_unload()


def test_get_active_voice_profile_single_source_of_truth():
    from src.config import AppConfig, get_active_voice_profile
    from src.speech import LOCAL_KOKORO_VOICES

    assert LOCAL_KOKORO_VOICES["af_heart"]["engineerName"] == "Heart"

    cfg = AppConfig()
    cfg.app.language = "en"
    cfg.ai.tts_engine = "local"
    cfg.ai.tts_voice_local = "am_michael"
    cfg.ai.tts_voice_en = "en-GB-SoniaNeural"
    cfg.ui.engineer_name = "Elena"  # Stale UI name must be ignored

    prof_local = get_active_voice_profile(cfg, local_ready=True)
    assert prof_local.engine == "local"
    assert prof_local.voice_id == "am_michael"
    assert prof_local.display_name == "Michael"
    assert prof_local.language == "en"

    cfg.ai.tts_voice_local = "af_heart"
    prof_heart = get_active_voice_profile(cfg, local_ready=True)
    assert prof_heart.display_name == "Heart"

    # Genuine unavailability falls back cleanly to Cloud voice & persona
    prof_fallback = get_active_voice_profile(cfg, local_ready=False)
    assert prof_fallback.engine == "cloud"
    assert prof_fallback.voice_id == "en-GB-SoniaNeural"
    assert prof_fallback.display_name == "Elena"

    # Indonesian forces Cloud Indonesian voice
    cfg.app.language = "id"
    prof_id = get_active_voice_profile(cfg, local_ready=True)
    assert prof_id.engine == "cloud"
    assert prof_id.voice_id == "id-ID-ArdiNeural"
    assert prof_id.display_name == "Ardi"
    assert prof_id.language == "id"


@pytest.mark.asyncio
async def test_dual_tts_waits_for_prewarm_without_cloud_fallback(tmp_path):
    from unittest.mock import patch
    from src.speech import DualTTSEngine, KOKORO_MODEL_FILENAME, KOKORO_VOICES_FILENAME

    (tmp_path / KOKORO_MODEL_FILENAME).write_bytes(b"onnx")
    (tmp_path / KOKORO_VOICES_FILENAME).write_bytes(b"voices")

    dual = DualTTSEngine(target_sample_rate=24000)
    dual.local.model_dir = tmp_path

    load_count = 0
    fake_kokoro = MagicMock()
    fake_kokoro.get_voices.return_value = ["bm_george", "am_michael"]
    fake_kokoro.create.return_value = (0.15 * np.ones(640, dtype=np.float32), 24000)

    def _slow_load():
        nonlocal load_count
        if dual.local._kokoro is not None:
            return dual.local._kokoro
        time.sleep(0.10)
        load_count += 1
        dual.local._kokoro = fake_kokoro
        return fake_kokoro

    async def _fail_cloud(*args, **kwargs):
        raise AssertionError("Cloud fallback must NOT be invoked while Local Kokoro is initializing!")

    try:
        with patch.object(dual.local, "deps_available", return_value=True), \
             patch.object(dual.local, "_load_kokoro_unlocked", side_effect=_slow_load), \
             patch.object(dual.cloud, "synthesize_to_pcm", side_effect=_fail_cloud):
            th = dual.prewarm_local_async()
            assert th is not None
            pcm, sr, used_engine = await dual.synthesize_to_pcm(
                "Radio check, loud and clear.",
                engine_pref="local",
                cloud_voice="en-GB-SoniaNeural",
                local_voice="am_michael",
                language="en",
                speaking_speed=1.05,
            )
            th.join(timeout=2.0)
            assert used_engine == "local"
            assert sr == 24000 and len(pcm) == 640
            assert load_count == 1
            fake_kokoro.create.assert_called_once()
            assert fake_kokoro.create.call_args.kwargs["voice"] == "am_michael"
    finally:
        dual.local.cancel_idle_unload()
