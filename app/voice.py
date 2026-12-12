"""Voice notes -> Arabic text with faster-whisper (runs locally on CPU, int8).

WHISPER_MODEL: tiny | base | small (default) | medium. Bigger is more accurate and slower.
The model is loaded on first use, so the text-only engine starts without it.
"""
import os
import tempfile

_model = None


def _get_model():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel

        _model = WhisperModel(os.getenv("WHISPER_MODEL", "small"), device="cpu", compute_type="int8")
    return _model


def transcribe(audio: bytes, suffix: str = ".ogg") -> str:
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(audio)
        path = f.name
    try:
        segments, _ = _get_model().transcribe(path, language="ar", vad_filter=True)
        return " ".join(s.text.strip() for s in segments).strip()
    finally:
        os.unlink(path)
