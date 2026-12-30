import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import stt
import voicenotes


class FakeModel:
    """Stands in for faster-whisper, so the tests need nothing installed."""

    def transcribe(self, path, language=None, vad_filter=False):
        if "broken" in path:
            raise RuntimeError("bad audio")
        parts = [
            SimpleNamespace(start=0.0, end=2.5, text=" Buy <milk> & bread. "),
            SimpleNamespace(start=3661.2, end=3662.0, text="   "),
        ]
        return iter(parts), SimpleNamespace(language=language or "en", duration=4.0)


class Tests(unittest.TestCase):
    segments = [stt.Segment(1.5, 3661.25, "Hello <there>")]

    def test_formats(self):
        self.assertEqual(voicenotes.render(self.segments, "txt"), "[00:00:01] Hello <there>\n")
        self.assertIn("1\n00:00:01,500 --> 01:01:01,250\nHello <there>", voicenotes.render(self.segments, "srt"))
        self.assertIn("00:00:01.500 --> 01:01:01.250\nHello &lt;there&gt;", voicenotes.render(self.segments, "vtt"))

    def test_rounding_carries_into_seconds(self):
        self.assertEqual(voicenotes.srt_time(1.9996), "00:00:02,000")

    def test_folder_batch_skip_and_errors(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for name in ("a.wav", "broken.mp3", "notes.txt"):
                (folder / name).write_bytes(b"x")
            files = voicenotes.audio_files([folder])
            self.assertEqual([f.name for f in files], ["a.wav", "broken.mp3"])

            messages = []
            self.assertEqual(voicenotes.transcribe_all(FakeModel(), files, show=messages.append), 1)
            self.assertEqual((folder / "a.wav.txt").read_text(encoding="utf-8"), "[00:00:00] Buy <milk> & bread.\n")
            self.assertFalse((folder / "broken.mp3.txt").exists())

            (folder / "a.wav.txt").write_text("my edits", encoding="utf-8")
            voicenotes.transcribe_all(FakeModel(), files[:1], show=messages.append)
            self.assertEqual((folder / "a.wav.txt").read_text(encoding="utf-8"), "my edits")

    def test_missing_file(self):
        with self.assertRaises(stt.SttError):
            stt.transcribe(FakeModel(), "nothing-here.wav")

    def test_incomplete_model_folder_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "model.bin").write_bytes(b"x")
            with self.assertRaisesRegex(stt.SttError, "tokenizer.json"):
                stt.find_model(folder)


if __name__ == "__main__":
    unittest.main()
