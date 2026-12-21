"""Spoken cues on the PC's speaker. The Jetson announces each cue in its state (``link.protocol.Cue``) when it happens;
``CuePlayer`` plays it. The lines are synthesised once with Piper (offline text to speech) and kept as WAV files.

    uv pip install piper-tts
    python -m piper.download_voices en_US-ryan-high      # in the directory --audio.voice points into
"""

import hashlib
import shutil
import subprocess
import wave
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, Optional

from link.protocol import Cue, StateMessage

CUE_LINES: Dict[Cue, str] = {
    Cue.WAITING_FOR_NEXT_PERSON: "Waiting for the next person.",
    Cue.WELCOME: "Welcome to Secret Santa!",
    Cue.HOLD_OUT_HANDS: "Please hold out your hands if you want a gift!",
    Cue.LOOKING_FOR_GIFT: "Looking for a gift for you!",
    Cue.OUT_OF_GIFTS: "Uh oh! Out of gifts, sorry!",
    Cue.HO_HO_HO: "Ho, ho, ho!",
}


@dataclass
class AudioConfig:
    enabled: bool = True
    """Play the Jetson's cues on this PC's default speaker."""
    voice: Path = Path("voices/en_US-ryan-high.onnx")
    """The Piper voice model; its ``.onnx.json`` config must sit beside it."""
    clips: Path = Path("audio_cues")
    """Where the synthesised lines are kept. A line is synthesised again when its text or the voice changes."""
    player: str = "paplay"
    """The command that plays a WAV file: ``paplay`` (PulseAudio/PipeWire, the desktop's default output) or ``aplay``."""


def synthesise_clips(config: AudioConfig) -> Dict[Cue, Path]:
    """Each cue's WAV file, synthesising the ones not made yet."""
    clip_paths = {}
    voice = None
    config.clips.mkdir(parents=True, exist_ok=True)
    for cue, line in CUE_LINES.items():
        fingerprint = hashlib.sha1(f"{config.voice.name}\n{line}".encode()).hexdigest()[:10]
        clip_paths[cue] = config.clips / f"{cue.value}_{fingerprint}.wav"
        if clip_paths[cue].exists():
            continue
        if voice is None:
            from piper_tts import PiperVoice

            voice = PiperVoice.load(config.voice)
        with wave.open(str(clip_paths[cue]), "wb") as clip:
            voice.synthesize_wav(line, clip)
    return clip_paths


class CuePlayer:
    """Plays each cue the Jetson announces, once, in order: a cue waits for the one playing to finish."""

    def __init__(self, config: AudioConfig) -> None:
        if shutil.which(config.player) is None:
            raise SystemExit(
                f"--audio.player {config.player} is not installed (or turn the cues off: --audio.no-enabled)"
            )
        if not config.voice.exists():
            raise SystemExit(
                f"no Piper voice at {config.voice}: download one with `python -m piper.download_voices en_US-ryan-high` "
                "in that directory and pass --audio.voice, or turn the cues off with --audio.no-enabled"
            )
        self._player = config.player
        self._clips = synthesise_clips(config)
        self._cues_heard: Optional[int] = None
        """The Jetson's cue count when last seen; None until the first state, whose cue is from before this PC."""
        self._playing: Optional[subprocess.Popen] = None
        self._waiting: Deque[Cue] = deque()

    def follow(self, state: Optional[StateMessage]) -> None:
        """Queue the cues announced since the last state, and start the next one once the speaker is free."""
        if state is not None:
            if self._cues_heard is not None and state.cues_announced > self._cues_heard:
                new_count = min(state.cues_announced - self._cues_heard, len(state.recent_cues))
                self._waiting.extend(state.recent_cues[-new_count:])
            self._cues_heard = state.cues_announced
        if self._waiting and (self._playing is None or self._playing.poll() is not None):
            self.play(self._waiting.popleft())

    def play(self, cue: Cue) -> None:
        print(f"[audio] {CUE_LINES[cue]}", flush=True)
        self._playing = subprocess.Popen(
            [self._player, str(self._clips[cue])], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )

    def stop(self) -> None:
        if self._playing is not None and self._playing.poll() is None:
            self._playing.terminate()
