# 05. Audio Ducking & Radio DSP Engine — PitVoice Pro

## 1. Overview
PitVoice Pro delivers high-fidelity motorsport radio immersion through two key audio subsystems:
1. **Windows Audio Ducking (`pycaw`)**: Automatically attenuates Assetto Corsa Competizione's game volume during radio comms so the engineer's voice is crystal-clear above twin-turbo GT3 engine roar.
2. **Pit-Radio DSP Effects Pipeline**: Applies second-order section (SOS) Butterworth bandpass filtering, harmonic saturation, analog static, and synthetic mic squelch beeps. All operations occur in RAM with zero disk I/O.

---

## 2. Windows Game Audio Ducking (`pycaw`)

### 2.1. Mechanism
Using `pycaw` (Python Core Audio Windows Library) and COM interfaces:
1. `AudioDucker` scans active WASAPI audio sessions matching `target_process_name` (default: `acc.exe`).
2. When radio transmission begins (either driver recording or engineer speaking):
   - Stores current game volume (typically 1.0 / 100%).
   - Smoothly transitions game volume down to `duck_level` (default: 0.35 / 35%) over 80ms.
3. When radio transmission concludes:
   - Holds ducked volume for a release margin (default: 250ms) to prevent awkward volume pumping between sentences.
   - Smoothly restores game volume back to original level over 150ms.
4. **Safety & Fallback**: If `acc.exe` is not found, or if running in testing mode, ducking gracefully bypasses without raising exceptions.

---

## 3. Zero-Disk In-Memory Audio I/O & Decoding

```
[ Microphone Input ]
         |
         v
[ sounddevice.InputStream ] -> Rolling 300ms Pre-Roll Ring Buffer in RAM
         |
         v
[ io.BytesIO ] -> in-memory WAV buffer (16 kHz, 16-bit Mono)
         |
         v
[ Groq Whisper STT API ]
```

```
[ Edge-TTS Async Stream ] -> in-memory MP3 byte chunks in RAM
         |
         v
[ miniaudio.decode() ] -> Zero-dependency pure-C in-memory MP3 decoder
         | (Decodes directly to Float32 NumPy array at 24 kHz in < 2ms)
         v
[ RadioDSPFilter ] (Bandpass SOS -> Tanh Saturation -> Static Mix)
         |
         v
[ Mic Squelch Clicks Attached ] (Onset Click + DSP Audio + Offset Click)
         |
         v
[ sounddevice.play ] -> Driver Headset
```

### 3.1. In-Memory MP3-to-PCM Decoding Strategy
To adhere strictly to zero external system dependencies (avoiding external FFmpeg binaries on Windows):
- `miniaudio>=1.59.0` is utilized. It is distributed as precompiled standalone binary wheels on PyPI.
- `miniaudio.decode(mp3_bytes, output_format=miniaudio.SampleFormat.FLOAT32, nchannels=1, sample_rate=24000)` decodes MP3 byte streams directly into raw sample buffers in RAM in less than 2 milliseconds with zero temporary disk files.

### 3.2. Audio Ducking Anti-Pumping Controller
During driver-initiated interactions:
- Ducking engages immediately when PTT is pressed (`LISTENING`).
- When PTT is released, the state becomes `THINKING`. Ducking is **held active** while Groq Whisper STT, Groq Llama 3.3 LLM, and Edge-TTS execute (~800ms–1200ms total).
- Ducking remains active while the engineer speaks (`SPEAKING`).
- Only after the final audio sample finishes playing is the volume smoothly ramped back up to 100%. This completely prevents distracting audio pumping during thinking pauses.


---

## 4. Digital Signal Processing (DSP) Pipeline

### 4.1. Second-Order Section (SOS) Butterworth Bandpass
- Imitates narrow-band UHF/VHF pit wall radio transceivers.
- **Passband**: 300 Hz to 3400 Hz.
- **Filter**: 4th-order Butterworth design using `scipy.signal.butter(N=4, Wn=[300, 3400], btype='bandpass', fs=sample_rate, output='sos')`.
- Applied via `scipy.signal.sosfilt(sos, pcm_data)`.

### 4.2. Tanh Soft-Clipping Saturation
- Adds characteristic analog warmth, mild harmonic distortion, and speaker compression:
  $$y[n] = \tanh(\text{gain} \cdot x[n])$$
  *(where default $\text{gain} = 1.8$, normalized to avoid clipping overflow)*.

### 4.3. Synthetic Mic Squelch & Radio Click Generator
Real motorsport radios produce distinctive RF squelch bursts and mic switch clicks:
- **Lead Click (Radio Open)**: A 25ms composite burst containing a 1.8 kHz decaying sine blip combined with a high-pass filtered white noise burst.
- **Tail Click (Radio Release)**: A 35ms double-click squelch burst confirming end of transmission.
- Generated purely mathematically with `numpy` at startup and cached in memory.

### 4.4. PTT Barge-in Preemption
Whenever the PTT button is triggered while audio is playing:
- `sounddevice.stop()` is invoked instantaneously.
- The active playback stream is killed, clearing the audio hardware buffer immediately.
- Game audio ducking transitions smoothly to the recording phase.
