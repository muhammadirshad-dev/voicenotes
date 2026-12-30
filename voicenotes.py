"""VoiceNotes: record or transcribe audio on your own computer."""
import argparse
import sys
import time
import wave
from pathlib import Path

import stt


def srt_time(seconds, mark=","):
    millis = round(seconds * 1000)
    return f"{stt.clock(millis // 1000)}{mark}{millis % 1000:03}"


def render(segments, style):
    if style == "srt":
        return "".join(
            f"{number}\n{srt_time(s.start)} --> {srt_time(s.end)}\n{s.text}\n\n"
            for number, s in enumerate(segments, 1)
        )
    if style == "vtt":
        return "WEBVTT\n\n" + "".join(
            f"{srt_time(s.start, '.')} --> {srt_time(s.end, '.')}\n"
            f"{s.text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')}\n\n"
            for s in segments
        )
    return "".join(f"[{stt.clock(s.start)}] {s.text}\n" for s in segments)


def audio_files(paths):
    """Expand folders into the audio files inside them."""
    found = []
    for path in map(Path, paths):
        if path.is_dir():
            found += sorted(p for p in path.iterdir() if p.suffix.lower() in stt.AUDIO_TYPES)
        else:
            found.append(path)
    return found


def output_path(audio, style, folder=None):
    return (Path(folder) if folder else audio.parent) / f"{audio.name}.{style}"


def transcribe_all(model, files, style="txt", folder=None, language=None, force=False, show=print):
    """Transcribe each file. Returns the number of files that failed."""
    failed = 0
    for audio in files:
        target = output_path(audio, style, folder)
        if target.exists() and not force:
            show(f"Skipped {audio.name}: {target.name} already exists (use --force to replace it).")
            continue
        show(f"Transcribing {audio.name} (long recordings take a while)...")
        try:
            segments, found = stt.transcribe(model, audio, language)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(render(segments, style), encoding="utf-8")
        except (stt.SttError, OSError) as error:
            show(str(error))
            failed += 1
            continue
        if segments:
            show(f"{audio.name} -> {target}  (language: {found})")
        else:
            show(f"{audio.name}: no speech found. Wrote an empty file: {target}")
    return failed


def record(path, rate=16000):
    """Record the microphone to a WAV file until Ctrl+C."""
    try:
        import sounddevice
    except (ImportError, OSError):
        raise stt.SttError("Recording needs sounddevice. Run:  pip install sounddevice") from None
    import queue

    blocks = queue.Queue()
    try:
        with wave.open(str(path), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(rate)
            with sounddevice.RawInputStream(
                samplerate=rate,
                channels=1,
                dtype="int16",
                callback=lambda data, frames, when, status: blocks.put(bytes(data)),
            ):
                print("Recording. Press Ctrl+C to stop.")
                started = time.monotonic()
                try:
                    while True:
                        out.writeframes(blocks.get())
                except KeyboardInterrupt:
                    pass
            while not blocks.empty():
                out.writeframes(blocks.get())
    except sounddevice.PortAudioError as error:
        raise stt.SttError(f"Could not use the microphone: {error}") from None
    print(f"Saved {path} ({stt.clock(time.monotonic() - started)})")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Turn speech into text on your own computer.")
    commands = parser.add_subparsers(dest="command", required=True)

    one = commands.add_parser("transcribe", help="transcribe audio files or folders")
    one.add_argument("paths", nargs="+")
    one.add_argument("--model", default="small", help="model name or folder (default: small)")
    one.add_argument("--format", default="txt", choices=["txt", "srt", "vtt"])
    one.add_argument("--language", help="for example en or ar (default: detect)")
    one.add_argument("--out", help="folder for the results (default: next to the audio)")
    one.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    one.add_argument("--force", action="store_true", help="replace existing results")

    two = commands.add_parser("record", help="record from the microphone")
    two.add_argument("file", nargs="?", help="WAV file to write (default: note-<date>.wav)")

    args = parser.parse_args(argv)
    try:
        if args.command == "record":
            path = Path(args.file or time.strftime("note-%Y%m%d-%H%M%S.wav"))
            if path.exists():
                raise stt.SttError(f"{path} already exists. Choose another name.")
            record(path)
            return 0
        files = audio_files(args.paths)
        if not files:
            raise stt.SttError("No audio files found.")
        model = stt.load_model(args.model, args.device)
        failed = transcribe_all(model, files, args.format, args.out, args.language, args.force)
        print("These are machine transcripts. Check names and numbers against the audio.")
        return 1 if failed else 0
    except stt.SttError as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    sys.exit(main())
