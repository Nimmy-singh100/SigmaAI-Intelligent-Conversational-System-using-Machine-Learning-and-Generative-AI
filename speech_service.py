from __future__ import annotations

import io
import math
import wave
from threading import Lock

import numpy as np
import torch
from scipy.signal import resample_poly
from transformers import (
    AutoModelForSpeechSeq2Seq,
    AutoProcessor,
    AutoTokenizer,
    VitsModel,
    pipeline,
)

from .config import settings


def decode_pcm_wav(audio_bytes: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(audio_bytes), "rb") as wav_file:
        channel_count = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        frame_count = wav_file.getnframes()
        frame_bytes = wav_file.readframes(frame_count)

    if sample_width != 2:
        raise ValueError("Only 16-bit PCM WAV audio is supported.")

    audio = np.frombuffer(frame_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if channel_count > 1:
        audio = audio.reshape(-1, channel_count).mean(axis=1)

    return audio, sample_rate


def encode_pcm_wav(audio: np.ndarray, sample_rate: int) -> bytes:
    clipped = np.clip(audio, -1.0, 1.0)
    pcm_audio = (clipped * 32767).astype(np.int16)

    with io.BytesIO() as buffer:
        with wave.open(buffer, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(pcm_audio.tobytes())
        return buffer.getvalue()


def resample_audio(audio: np.ndarray, original_rate: int, target_rate: int) -> np.ndarray:
    if original_rate == target_rate:
        return audio.astype(np.float32)

    divisor = math.gcd(original_rate, target_rate)
    up = target_rate // divisor
    down = original_rate // divisor
    return resample_poly(audio, up, down).astype(np.float32)


class AutomaticSpeechRecognitionService:
    def __init__(self) -> None:
        self._lock = Lock()
        self._pipeline = None

    def _ensure_pipeline(self) -> None:
        if self._pipeline is not None:
            return

        with self._lock:
            if self._pipeline is not None:
                return

            processor = AutoProcessor.from_pretrained(settings.asr_model_id)
            model = AutoModelForSpeechSeq2Seq.from_pretrained(settings.asr_model_id)
            self._pipeline = pipeline(
                "automatic-speech-recognition",
                model=model,
                tokenizer=processor.tokenizer,
                feature_extractor=processor.feature_extractor,
            )

    def transcribe(self, audio_bytes: bytes) -> str:
        self._ensure_pipeline()
        audio, sample_rate = decode_pcm_wav(audio_bytes)
        audio = resample_audio(audio, sample_rate, settings.asr_sample_rate)

        with self._lock:
            result = self._pipeline(
                {"raw": audio, "sampling_rate": settings.asr_sample_rate}
            )

        transcript = str(result.get("text", "")).strip()
        if not transcript:
            raise ValueError("No speech could be transcribed from the audio.")
        return transcript


class TextToSpeechService:
    def __init__(self) -> None:
        self._lock = Lock()
        self._tokenizer = None
        self._model = None

    def _ensure_model(self) -> None:
        if self._tokenizer is not None and self._model is not None:
            return

        with self._lock:
            if self._tokenizer is None:
                self._tokenizer = AutoTokenizer.from_pretrained(settings.tts_model_id)
            if self._model is None:
                self._model = VitsModel.from_pretrained(settings.tts_model_id)

    def synthesize(self, text: str) -> tuple[bytes, int]:
        self._ensure_model()
        spoken_text = text.strip()[: settings.max_tts_characters]
        if not spoken_text:
            raise ValueError("Cannot synthesize empty text.")

        inputs = self._tokenizer(spoken_text, return_tensors="pt")
        with self._lock:
            with torch.no_grad():
                waveform = self._model(**inputs).waveform

        sample_rate = int(self._model.config.sampling_rate)
        audio = waveform.squeeze().cpu().numpy()
        return encode_pcm_wav(audio, sample_rate), sample_rate
