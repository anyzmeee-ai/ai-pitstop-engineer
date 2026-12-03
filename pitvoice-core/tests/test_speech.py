import pytest
import io
import sys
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
