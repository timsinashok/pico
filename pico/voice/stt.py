"""Getting words in. Microphone if available, keyboard otherwise.

Both backends present the same non-blocking interface — ``poll()`` returns a
finished utterance or None — so the control loop never stalls waiting for a
human. That matters: a robot that freezes mid-drive while listening will fall
off the desk.
"""

from __future__ import annotations

import logging
import queue
import sys
import threading

log = logging.getLogger("pico.stt")


class Listener:
    def start(self) -> None: ...

    def poll(self) -> str | None:
        """Return a completed utterance, or None if nobody has said anything."""
        return None

    def stop(self) -> None: ...

    def __enter__(self) -> "Listener":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()


class NullListener(Listener):
    pass


class TextListener(Listener):
    """Type commands instead of speaking them. Same downstream path."""

    def __init__(self, prompt: str = "pico> "):
        self.q: queue.Queue[str] = queue.Queue()
        self.prompt = prompt
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self) -> None:
        while not self._stop.is_set():
            try:
                line = input(self.prompt)
            except (EOFError, KeyboardInterrupt):
                self.q.put("stop")
                return
            if line.strip():
                self.q.put(line.strip())

    def poll(self) -> str | None:
        try:
            return self.q.get_nowait()
        except queue.Empty:
            return None

    def stop(self) -> None:
        self._stop.set()


class WhisperListener(Listener):
    """faster-whisper + an energy gate: transcribe when the speaker pauses."""

    RATE = 16000

    def __init__(self, model: str = "base.en", device: int | None = None,
                 energy: float = 0.02, silence_s: float = 0.6, min_speech_s: float = 0.35):
        import numpy as np  # noqa: PLC0415
        import sounddevice as sd  # noqa: PLC0415
        from faster_whisper import WhisperModel  # noqa: PLC0415

        self.np, self.sd = np, sd
        self.model = WhisperModel(model, compute_type="int8")
        self.device = device
        self.energy = energy
        self.silence_s = silence_s
        self.min_speech_s = min_speech_s
        self.q: queue.Queue[str] = queue.Queue()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._listen, daemon=True)
        self._thread.start()

    def _listen(self) -> None:
        np, sd = self.np, self.sd
        block = 1600                                  # 100 ms
        speech: list = []
        quiet = 0.0
        with sd.InputStream(samplerate=self.RATE, channels=1, dtype="float32",
                            blocksize=block, device=self.device) as stream:
            while not self._stop.is_set():
                chunk, _ = stream.read(block)
                chunk = chunk[:, 0]
                loud = float(np.sqrt(np.mean(chunk ** 2))) > self.energy
                if loud:
                    speech.append(chunk)
                    quiet = 0.0
                elif speech:
                    speech.append(chunk)
                    quiet += block / self.RATE
                    if quiet >= self.silence_s:
                        audio = np.concatenate(speech)
                        speech, quiet = [], 0.0
                        if len(audio) / self.RATE >= self.min_speech_s:
                            self._transcribe(audio)

    def _transcribe(self, audio) -> None:
        try:
            segments, _ = self.model.transcribe(audio, language="en", beam_size=1)
            text = " ".join(s.text for s in segments).strip()
        except Exception as exc:  # noqa: BLE001
            log.warning("transcription failed: %s", exc)
            return
        if text:
            self.q.put(text)

    def poll(self) -> str | None:
        try:
            return self.q.get_nowait()
        except queue.Empty:
            return None

    def stop(self) -> None:
        self._stop.set()


def make_listener(backend: str = "auto", model: str = "base.en",
                  device: int | None = None, energy: float = 0.02) -> Listener:
    if backend == "none":
        return NullListener()
    if backend in ("auto", "whisper"):
        try:
            listener = WhisperListener(model=model, device=device, energy=energy)
            log.info("voice: faster-whisper (%s)", model)
            return listener
        except Exception as exc:  # noqa: BLE001
            if backend == "whisper":
                raise
            log.info("no speech backend (%s); type commands instead", exc.__class__.__name__)
    if not sys.stdin.isatty():
        return NullListener()
    return TextListener()
