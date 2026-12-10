"""The speaker's hardware volume, through ``amixer``.

It lives in this service because this container is the one holding the sound
card (/dev/snd, the host's audio group, alsa-utils), and the value is the
card's own mixer control, so it applies to everything played on the speaker
rather than to speech alone.

Nothing is cached: the mixer is the truth, another process (or a hand on the
robot running ``alsamixer``) can move it, and a read is a few milliseconds.
"""

import re
import subprocess
from typing import Callable, List

import structlog

from syncai_tts.config import Settings
from syncai_tts.errors import Failure, UnavailableError
from syncai_tts.player import resolve_playback_device

# amixer answers in milliseconds; past this the card is wedged or mid-replug.
_AMIXER_TIMEOUT_S = 5.0


def card_args(device: str) -> List[str]:
    """``-c <card>`` for the playback device the player would open.

    ``plughw:2,0`` (from the udev link) gives ``2``; the by-name fallback
    ``plughw:CARD=CD002AUDIO,DEV=0`` gives ``CD002AUDIO``. Anything else (a
    laptop's ``default``) leaves the choice to amixer's own default card.
    """
    match = re.match(r"plughw:(?:CARD=)?([^,]+)", device)
    return ["-c", match.group(1)] if match else []


class SpeakerMixer:
    def __init__(
        self,
        logger: structlog.stdlib.BoundLogger,
        settings: Settings,
        run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    ):
        self._logger = logger
        self._settings = settings
        self._run = run

    def get(self) -> int:
        """The speaker's volume, 0-100."""
        return self._amixer("sget", self._settings.mixer_control)

    def set(self, percent: int) -> int:
        """Set the volume and answer with what the mixer reports afterwards.

        Not ``percent`` itself: the card has a few dozen steps, so 70 may land
        on 68, and a caller shown 70 would be shown a request, not a reading.
        """
        return self._amixer("sset", self._settings.mixer_control, f"{percent}%")

    def _amixer(self, *args: str) -> int:
        # Resolved per call, as the player does per utterance: a replug moves
        # the card number and the udev link with it.
        device = resolve_playback_device(
            self._settings.speaker_pcm_link, self._settings.fallback_device
        )
        # -M: percent on the mapped (perceptual) scale alsamixer shows, on the
        # read and the write alike so a value set is the value read back.
        command = ["amixer", "-M", *card_args(device), *args]

        # The sentences below reach an operator's screen through the backend;
        # amixer's own words go to the log.
        try:
            result = self._run(
                command,
                capture_output=True,
                text=True,
                timeout=_AMIXER_TIMEOUT_S,
                check=False,
            )
        except FileNotFoundError:
            self._logger.error("[SpeakerMixer] amixer is not installed")
            raise UnavailableError(
                "The speaker's volume control is not installed on this robot.",
                code=Failure.PLAYER_UNAVAILABLE,
            )
        except subprocess.TimeoutExpired:
            self._logger.error("[SpeakerMixer] amixer timed out", command=command)
            raise self._failed()

        match = re.search(r"\[(\d+)%\]", result.stdout or "")
        if result.returncode != 0 or match is None:
            self._logger.error(
                "[SpeakerMixer] amixer failed",
                command=command,
                returncode=result.returncode,
                stderr=(result.stderr or "").strip(),
            )
            raise self._failed()

        return int(match.group(1))

    @staticmethod
    def _failed() -> UnavailableError:
        return UnavailableError(
            "The speaker's volume could not be read or set. "
            "Check that the speaker is plugged in.",
            code=Failure.MIXER_FAILED,
        )
