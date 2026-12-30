"""Speech to text on this computer with faster-whisper.

Nothing here downloads anything except download(), which you run on purpose.
"""
import os
from dataclasses import dataclass

AUDIO_TYPES = {".wav", ".mp3", ".m4a", ".mp4", ".ogg", ".flac", ".webm", ".aac", ".wma", ".opus"}
INSTALL_HELP = "faster-whisper is not installed. Run:  pip install faster-whisper"


class SttError(Exception):
    pass


@dataclass
class Segment:
    start: float
    end: float
    text: str


def clock(seconds):
    hours, rest = divmod(int(seconds), 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours:02}:{minutes:02}:{secs:02}"


def find_model(name):
    """Return the folder of a model that is already on this computer."""
    if os.path.isdir(name):
        folder = name
    else:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        try:
            from faster_whisper.utils import download_model
        except ImportError:
            raise SttError(INSTALL_HELP) from None
        try:
            folder = download_model(name, local_files_only=True)
        except Exception as error:
            raise SttError(
                f"The model '{name}' is not on this computer yet ({type(error).__name__}).\n"
                f"Download it once, with internet:  python stt.py {name}"
            ) from None
    # Without tokenizer.json faster-whisper would fetch one from the internet, so stop here instead.
    for needed in ("model.bin", "tokenizer.json", "config.json"):
        if not os.path.isfile(os.path.join(folder, needed)):
            raise SttError(f"The model folder is incomplete: {needed} is missing in {folder}")
    return folder


def load_model(name, device="cpu"):
    folder = find_model(name)
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise SttError(INSTALL_HELP) from None
    return WhisperModel(folder, device=device, compute_type="int8" if device == "cpu" else "default")


def decode_audio(path):
    """Read any audio or video file as 16 kHz mono samples with PyAV."""
    import av
    import numpy

    resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
    chunks = []
    with av.open(str(path)) as container:
        for frame in container.decode(audio=0):
            chunks += [part.to_ndarray().reshape(-1) for part in resampler.resample(frame)]
    chunks += [part.to_ndarray().reshape(-1) for part in resampler.resample(None)]
    if not chunks:
        return numpy.zeros(0, dtype=numpy.float32)
    return numpy.concatenate(chunks).astype(numpy.float32) / 32768.0


def _run(model, path, language):
    try:
        return model.transcribe(str(path), language=language, vad_filter=True)
    except TypeError as error:
        # faster-whisper 1.2.1 cannot open files with PyAV 19, so read the audio ourselves.
        if "metadata_errors" not in str(error):
            raise
        return model.transcribe(decode_audio(path), language=language, vad_filter=True)


def transcribe(model, path, language=None):
    """Return (segments, language). `model` is a WhisperModel or anything with the same transcribe()."""
    if not os.path.isfile(path):
        raise SttError(f"No such file: {path}")
    try:
        parts, info = _run(model, path, language)
        segments = []
        for part in parts:  # the work happens while we read the parts
            text = part.text.strip()
            if text:
                segments.append(Segment(part.start, part.end, text))
    except Exception as error:
        raise SttError(f"Could not transcribe {path}: {error}") from None
    return segments, info.language


def download(name):
    """The only function that uses the internet."""
    try:
        from faster_whisper.utils import download_model
    except ImportError:
        raise SttError(INSTALL_HELP) from None
    return download_model(name)


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        sys.exit("Usage: python stt.py MODEL     (tiny, base, small, medium, large-v3, turbo)")
    try:
        print("Model saved in", download(sys.argv[1]))
    except Exception as error:
        sys.exit(f"Download failed: {error}")
