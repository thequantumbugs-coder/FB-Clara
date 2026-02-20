"""
Audio pipeline: record (VAD), Sarvam STT, Sarvam TTS + playback.

Expected config attributes:
  SARVAM_API_KEY (required)
  AUDIO_SAMPLE_RATE (default 16000)
  AUDIO_CHANNELS (default 1)
  TEMP_DIR (required)
  Optional: VAD_MODE, SILENCE_STOP_SECONDS, SPEECH_START_TIMEOUT_SECONDS,
            SARVAM_STT_URL, SARVAM_TTS_URL
"""
from __future__ import annotations

import asyncio
import base64
import io
import logging
import tempfile
import time
import wave
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import sounddevice as sd
import webrtcvad

logger = logging.getLogger(__name__)

# Defaults when not in config (do not invent new config names silently)
DEFAULT_VAD_MODE = 2
DEFAULT_SILENCE_STOP_SECONDS = 1.5
DEFAULT_SPEECH_START_TIMEOUT_SECONDS = 10
DEFAULT_FRAME_MS = 20
PRE_ROLL_MS = 300
DEFAULT_SARVAM_STT_URL = "https://api.sarvam.ai/speech-to-text"
DEFAULT_SARVAM_TTS_URL = "https://api.sarvam.ai/text-to-speech"
STT_TIMEOUT_SECONDS = 30
TTS_TIMEOUT_SECONDS = 30
STT_MAX_RETRIES = 2
SARVAM_MODEL_STT = "saaras:v3"
SARVAM_MODEL_TTS = "bulbul:v3"
DEFAULT_TTS_SPEAKER = "shubh"
# Max recording duration to avoid unbounded buffer (seconds)
MAX_RECORDING_SECONDS = 60

# UI language code -> Sarvam target_language_code (for TTS)
TTS_LANGUAGE_CODES: dict[str, str] = {
    "en": "en-IN",
    "hi": "hi-IN",
    "kn": "kn-IN",
    "ta": "ta-IN",
    "te": "te-IN",
    "ml": "ml-IN",
}


class AudioPipelineError(Exception):
    """Base for pipeline errors."""


class NoInputDeviceError(AudioPipelineError):
    """No input device or permission denied."""


class SpeechStartTimeoutError(AudioPipelineError):
    """Timeout waiting for speech to start."""


class AudioBufferOverflowError(AudioPipelineError):
    """Recording buffer exceeded max duration."""


class TranscriptionError(AudioPipelineError):
    """STT request failed."""


class SpeakError(AudioPipelineError):
    """TTS or playback failed."""


def _record_audio_sync(
    sample_rate: int,
    channels: int,
    frame_duration_ms: int,
    vad_mode: int,
    silence_stop_seconds: float,
    speech_start_timeout_seconds: float,
    temp_dir: Path,
    device: int | None,
) -> str:
    """Blocking record: VAD start/stop, pre-roll, write WAV. Raises on error."""
    frame_size = int(sample_rate * frame_duration_ms / 1000)  # samples per frame
    frame_bytes = frame_size * 2  # 16-bit
    pre_roll_frames = max(1, int(PRE_ROLL_MS / frame_duration_ms))
    silence_frames_to_stop = max(1, int(silence_stop_seconds * 1000 / frame_duration_ms))
    max_frames = int(MAX_RECORDING_SECONDS * sample_rate / frame_size)

    vad = webrtcvad.Vad(vad_mode)
    pre_roll: list[bytes] = []
    recorded: list[bytes] = []
    silence_count = 0
    speech_started = False
    start_time = time.monotonic()

    def is_speech(buf: bytes) -> bool:
        if len(buf) != frame_bytes:
            return False
        try:
            return vad.is_speech(buf, sample_rate)
        except Exception:
            return False

    try:
        stream = sd.InputStream(
            device=device,
            samplerate=sample_rate,
            channels=channels,
            dtype="int16",
            blocksize=frame_size,
        )
    except Exception as e:
        raise NoInputDeviceError(f"Failed to open input device: {e}") from e

    try:
        stream.start()
        while True:
            frame, _ = stream.read(frame_size)
            if frame is None or len(frame) == 0:
                break
            raw = frame.tobytes()
            if len(raw) != frame_bytes:
                continue
            is_speech_frame = is_speech(raw)

            if not speech_started:
                pre_roll.append(raw)
                if len(pre_roll) > pre_roll_frames:
                    pre_roll.pop(0)
                if is_speech_frame:
                    speech_started = True
                    recorded = list(pre_roll)
                    recorded.append(raw)
                    silence_count = 0
                else:
                    if time.monotonic() - start_time > speech_start_timeout_seconds:
                        raise SpeechStartTimeoutError(
                            f"No speech detected within {speech_start_timeout_seconds}s"
                        )
            else:
                recorded.append(raw)
                if len(recorded) > max_frames:
                    raise AudioBufferOverflowError(
                        f"Recording exceeded {MAX_RECORDING_SECONDS}s"
                    )
                if is_speech_frame:
                    silence_count = 0
                else:
                    silence_count += 1
                    if silence_count >= silence_frames_to_stop:
                        break
    finally:
        stream.stop()
        stream.close()

    if not recorded:
        raise SpeechStartTimeoutError("No speech recorded")

    temp_dir.mkdir(parents=True, exist_ok=True)
    fd, path = tempfile.mkstemp(suffix=".wav", dir=str(temp_dir))
    try:
        with open(fd, "wb") as f:
            with wave.open(f, "wb") as wav:
                wav.setnchannels(channels)
                wav.setsampwidth(2)
                wav.setframerate(sample_rate)
                wav.writeframes(b"".join(recorded))
        return str(Path(path).resolve())
    except Exception:
        Path(path).unlink(missing_ok=True)
        raise


class AudioPipeline:
    """Record from mic (VAD), transcribe via Sarvam STT, speak via Sarvam TTS."""

    def __init__(self, config: Any) -> None:
        self.sample_rate = getattr(config, "AUDIO_SAMPLE_RATE", 16000)
        self.channels = getattr(config, "AUDIO_CHANNELS", 1)
        self.frame_duration_ms = DEFAULT_FRAME_MS
        self.vad_mode = getattr(config, "VAD_MODE", DEFAULT_VAD_MODE)
        self.silence_stop_seconds = getattr(
            config, "SILENCE_STOP_SECONDS", DEFAULT_SILENCE_STOP_SECONDS
        )
        self.speech_start_timeout_seconds = getattr(
            config, "SPEECH_START_TIMEOUT_SECONDS", DEFAULT_SPEECH_START_TIMEOUT_SECONDS
        )
        temp_dir = getattr(config, "TEMP_DIR", tempfile.gettempdir())
        self.temp_dir = Path(temp_dir)
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        self.sarvam_api_key = getattr(config, "SARVAM_API_KEY", "")
        self.sarvam_stt_url = getattr(config, "SARVAM_STT_URL", DEFAULT_SARVAM_STT_URL)
        self.sarvam_tts_url = getattr(config, "SARVAM_TTS_URL", DEFAULT_SARVAM_TTS_URL)
        self._device = getattr(config, "MIC_DEVICE_INDEX", None)

    async def record_audio(self) -> str:
        """Record from default microphone until user stops speaking; return WAV path."""
        return await asyncio.to_thread(
            _record_audio_sync,
            self.sample_rate,
            self.channels,
            self.frame_duration_ms,
            self.vad_mode,
            self.silence_stop_seconds,
            self.speech_start_timeout_seconds,
            self.temp_dir,
            self._device,
        )

    async def transcribe(self, audio_path: str, target_language: str) -> dict[str, Any]:
        """Send WAV to Sarvam STT (translate to English); return structured result."""
        result: dict[str, Any] = {
            "text": "",
            "source_language": None,
            "confidence": None,
            "raw": {},
        }
        last_error: Exception | None = None
        last_status: int | None = None
        for attempt in range(STT_MAX_RETRIES + 1):
            try:
                async with httpx.AsyncClient(timeout=STT_TIMEOUT_SECONDS) as client:
                    with open(audio_path, "rb") as f:
                        files = {"file": (Path(audio_path).name, f, "audio/wav")}
                        data = {"model": SARVAM_MODEL_STT, "mode": "translate"}
                        headers = {
                            "api-subscription-key": self.sarvam_api_key,
                        }
                        resp = await client.post(
                            self.sarvam_stt_url,
                            headers=headers,
                            data=data,
                            files=files,
                        )
                last_status = resp.status_code
                raw_body = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
                result["raw"] = raw_body

                if resp.status_code != 200:
                    snippet = str(raw_body)[:500] if raw_body else resp.text[:500]
                    raise TranscriptionError(
                        f"Sarvam STT returned {resp.status_code}: {snippet}"
                    )

                result["text"] = raw_body.get("transcript", "")
                result["source_language"] = raw_body.get("language_code")
                result["confidence"] = raw_body.get("confidence")
                return result
            except httpx.TimeoutException as e:
                last_error = TranscriptionError(f"STT timeout: {e}")
                logger.warning("STT timeout (attempt %s)", attempt + 1)
            except httpx.RequestError as e:
                last_error = TranscriptionError(f"STT request error: {e}")
                logger.warning("STT request error (attempt %s): %s", attempt + 1, e)
            except TranscriptionError:
                raise
            if attempt < STT_MAX_RETRIES and last_status is not None and last_status >= 500:
                await asyncio.sleep(2**attempt)
            else:
                break
        if last_error:
            raise last_error
        return result

    async def speak(self, text: str, language_code: str) -> None:
        """Convert text to speech via Sarvam TTS and play with sounddevice."""
        target = TTS_LANGUAGE_CODES.get(language_code, "en-IN")
        headers = {
            "api-subscription-key": self.sarvam_api_key,
            "Content-Type": "application/json",
        }
        payload = {
            "text": text,
            "target_language_code": target,
            "speaker": DEFAULT_TTS_SPEAKER,
            "model": SARVAM_MODEL_TTS,
        }
        try:
            async with httpx.AsyncClient(timeout=TTS_TIMEOUT_SECONDS) as client:
                resp = await client.post(
                    self.sarvam_tts_url,
                    headers=headers,
                    json=payload,
                )
        except httpx.TimeoutException as e:
            raise SpeakError(f"TTS timeout: {e}") from e
        except httpx.RequestError as e:
            raise SpeakError(f"TTS request error: {e}") from e

        if resp.status_code != 200:
            try:
                body = resp.json()
                snippet = str(body)[:500]
            except Exception:
                snippet = resp.text[:500]
            raise SpeakError(f"Sarvam TTS returned {resp.status_code}: {snippet}")

        try:
            data = resp.json()
            audios = data.get("audios") or []
            if not audios:
                raise SpeakError("TTS returned no audio")
            b64 = audios[0]
            audio_bytes = base64.b64decode(b64)
        except (ValueError, KeyError) as e:
            raise SpeakError(f"Invalid TTS response: {e}") from e

        # Sarvam WAV is typically 24kHz; play via sounddevice in a thread.
        def _play_wav_sync() -> None:
            with wave.open(io.BytesIO(audio_bytes), "rb") as wav:
                sr = wav.getframerate()
                nch = wav.getnchannels()
                width = wav.getsampwidth()
                pcm = wav.readframes(wav.getnframes())
            if width != 2:
                raise SpeakError(f"Unsupported TTS sample width: {width}")
            arr = np.frombuffer(pcm, dtype=np.int16)
            if nch == 2:
                arr = arr.reshape(-1, 2)
            sd.play(arr, samplerate=sr, blocking=True)

        await asyncio.to_thread(_play_wav_sync)
