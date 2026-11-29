"""Speech synthesis for support replies with Hugging Face TTS."""

import re
import wave
from pathlib import Path

import numpy as np

from ..config import (
    TTS_MAX_WORDS,
    TTS_MODEL,
    TTS_OUTPUT_FOLDER,
    TTS_SAMPLE_RATE,
    TTS_VOCODER_MODEL,
)

_PIPELINE = None
_PIPELINE_KEY = None


def load_tts_pipeline(model=TTS_MODEL, vocoder_model=TTS_VOCODER_MODEL, device="cpu"):
    """Load and cache the SpeechT5 text-to-speech components on first use."""
    global _PIPELINE, _PIPELINE_KEY
    key = (model, vocoder_model, device)
    if _PIPELINE is not None and _PIPELINE_KEY == key:
        return _PIPELINE

    try:
        from transformers import (
            SpeechT5ForTextToSpeech,
            SpeechT5HifiGan,
            SpeechT5Processor,
        )
    except ImportError as exc:
        raise RuntimeError("Day 17 needs transformers. Install with: pip install transformers") from exc

    pipeline = {
        "processor": SpeechT5Processor.from_pretrained(model),
        "model": SpeechT5ForTextToSpeech.from_pretrained(model).to(device),
        "vocoder": SpeechT5HifiGan.from_pretrained(vocoder_model).to(device),
        "device": device,
        "model_name": model,
    }
    _PIPELINE = pipeline
    _PIPELINE_KEY = key
    return pipeline


def trim_for_speech(text, max_words=TTS_MAX_WORDS):
    """Keep a support reply short enough to sound natural when read aloud."""
    words = str(text or "").split()
    if not words:
        raise ValueError("TTS text must not be empty")
    if max_words and len(words) > max_words:
        words = words[:max_words]
        words[-1] = words[-1].rstrip(".,;:") + "..."
    return " ".join(words)


def default_speaker_embedding(device="cpu"):
    """Use a neutral speaker vector when no voice sample is supplied."""
    import torch

    return torch.zeros((1, 512), device=device)


def write_wav(speech, output_path, sample_rate=TTS_SAMPLE_RATE):
    """Write a mono PCM WAV with Python's standard wave module."""
    if hasattr(speech, "detach"):
        speech = speech.detach().cpu().numpy()
    array = np.asarray(speech, dtype=np.float32).reshape(-1)
    if array.size == 0:
        raise ValueError("TTS produced an empty waveform")

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(array, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())
    return path


class VoiceSynthesizer:
    """Turn a support reply into a playable WAV file."""

    def __init__(
        self,
        pipeline=None,
        model=TTS_MODEL,
        vocoder_model=TTS_VOCODER_MODEL,
        output_folder=TTS_OUTPUT_FOLDER,
        device="cpu",
        pipeline_factory=None,
    ):
        self.model = model
        self.vocoder_model = vocoder_model
        self.output_folder = Path(output_folder)
        self.device = device
        self.pipeline = pipeline
        self.pipeline_factory = pipeline_factory

    @property
    def active_pipeline(self):
        if self.pipeline is None:
            if self.pipeline_factory is not None:
                self.pipeline = self.pipeline_factory()
            else:
                self.pipeline = load_tts_pipeline(
                    self.model, self.vocoder_model, self.device
                )
        return self.pipeline

    def synthesize(
        self,
        text,
        output_path=None,
        speaker_embedding=None,
        sample_rate=TTS_SAMPLE_RATE,
        max_words=TTS_MAX_WORDS,
    ):
        """Synthesize speech and return a small artifact describing the file."""
        clean = trim_for_speech(text, max_words)
        pipeline = self.active_pipeline
        if isinstance(pipeline, dict):
            processor = pipeline["processor"]
            model = pipeline["model"]
            vocoder = pipeline["vocoder"]
            device = pipeline.get("device", self.device)
        else:
            processor = pipeline.processor
            model = pipeline.model
            vocoder = pipeline.vocoder
            device = getattr(pipeline, "device", self.device)

        inputs = processor(text=clean, return_tensors="pt")
        input_ids = inputs["input_ids"]
        if hasattr(input_ids, "to"):
            input_ids = input_ids.to(device)
        if speaker_embedding is None:
            speaker_embedding = default_speaker_embedding(device)
        speech = model.generate_speech(input_ids, speaker_embedding, vocoder=vocoder)

        if output_path is None:
            slug = re.sub(r"[^a-z0-9]+", "-", clean.lower()).strip("-")[:48]
            output_path = self.output_folder / f"{slug or 'reply'}.wav"
        path = write_wav(speech, output_path, sample_rate)
        return {
            "output": str(path),
            "text": clean,
            "word_count": len(clean.split()),
            "sample_rate": sample_rate,
            "model": self.model,
        }


def synthesize_support_reply(reply, output_path=None, synthesizer=None, **kwargs):
    """Speak one assistant answer using the shared voice module."""
    artifact = (synthesizer or VoiceSynthesizer()).synthesize(
        reply, output_path=output_path, **kwargs
    )
    artifact["source"] = "Day 14 support answer"
    return artifact
