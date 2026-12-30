# VoiceNotes

**Turn recordings into text without sending your voice to anyone.**

Voice memos, interviews, classroom observations and audit visits are often private. VoiceNotes transcribes them on your own computer with [faster-whisper](https://github.com/SYSTRAN/faster-whisper).

## Features

- Transcribes one file or a whole folder
- Plain text with timestamps, or SRT / VTT subtitles
- Records from your microphone
- Skips files that already have a result, so your corrections are not overwritten
- Never downloads anything while transcribing

## Setup (needs internet once)

Python 3.12:

```
pip install faster-whisper
python stt.py small
```

The second line downloads a speech model. Smaller models (`tiny`, `base`) are faster; larger ones (`medium`, `large-v3`, `turbo`) are usually more accurate but need more memory and time.

To record from the microphone, also run `pip install sounddevice`.

## Use

```
python voicenotes.py record memo.wav
python voicenotes.py transcribe memo.wav
python voicenotes.py transcribe interviews/ --out transcripts --language ar
python voicenotes.py transcribe lesson.mp4 --format srt
```

The result is saved as `memo.wav.txt` (or `.srt`, `.vtt`).

## How it works

`stt.py` finds the model already on your disk, checks that it is complete and runs it. `voicenotes.py` handles files and formats. No separate FFmpeg install is needed: faster-whisper reads audio with the PyAV library. faster-whisper 1.2.1 fails to open files with PyAV 19, so `stt.py` then reads the audio with PyAV itself.

## Limits

- Transcripts contain mistakes, especially names, numbers, accents, noisy rooms and mixed languages. Accuracy has not been measured here. Check against the audio before relying on a transcript.
- Whisper can invent text during silence or noise. A voice filter reduces this but does not remove it.
- It does not say who is speaking.
- One language is detected for each file. Set `--language` if detection is wrong.
- Get permission before recording people, and follow your organisation's rules for storing recordings.
- GPU use (`--device cuda`) needs NVIDIA libraries; see the faster-whisper instructions.

## Run the tests

No installs or models needed:

```
python -m unittest discover -s tests
```

## Ideas for contributions

- Speaker labels
- A list of names and terms to help spelling
- Join many transcripts into one document

## License

[MIT](LICENSE). faster-whisper and the Whisper models are also released under the MIT License.
