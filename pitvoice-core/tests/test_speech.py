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
