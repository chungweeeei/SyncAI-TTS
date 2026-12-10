"""The speaker's volume: what is sent to amixer, and what is made of its answer."""

import subprocess

import pytest

from syncai_tts.errors import Failure, UnavailableError
from syncai_tts.mixer import SpeakerMixer, card_args

from .conftest import make_settings


@pytest.mark.parametrize(
    "device, expected",
    [
        # From the udev link: the live card number.
        ("plughw:2,0", ["-c", "2"]),
        # The by-name fallback, which survives a replug.
        ("plughw:CARD=CD002AUDIO,DEV=0", ["-c", "CD002AUDIO"]),
        # Not a card at all: amixer's own default.
        ("default", []),
    ],
)
def test_the_mixer_is_the_card_the_player_plays_on(device, expected):
    assert card_args(device) == expected


def test_get_reads_the_first_percentage_amixer_prints(mixer, amixer):
    amixer.percent = 70

    assert mixer.get() == 70
    # -M: the perceptual scale, the same on the read as on the write.
    assert amixer.commands == [["amixer", "-M", "-c", "TEST", "sget", "PCM"]]


def test_set_answers_with_the_reading_not_the_request(mixer, amixer):
    amixer.step = 5

    assert mixer.set(47) == 45
    assert amixer.commands == [["amixer", "-M", "-c", "TEST", "sset", "PCM", "47%"]]


def test_the_control_is_the_one_configured(logger, amixer):
    settings = make_settings(mixer_control="Speaker")
    mixer = SpeakerMixer(logger=logger, settings=settings, run=amixer)

    mixer.get()

    assert amixer.commands[0][-2:] == ["sget", "Speaker"]


@pytest.mark.parametrize(
    "raises, returncode, code",
    [
        (FileNotFoundError("amixer"), 0, Failure.PLAYER_UNAVAILABLE),
        (subprocess.TimeoutExpired("amixer", 5.0), 0, Failure.MIXER_FAILED),
        # Speaker unplugged, or a control the card does not have.
        (None, 1, Failure.MIXER_FAILED),
    ],
)
def test_a_mixer_that_cannot_answer_is_unavailable(mixer, amixer, raises, returncode, code):
    amixer.raises = raises
    amixer.returncode = returncode

    with pytest.raises(UnavailableError) as caught:
        mixer.get()

    assert caught.value.code is code
    assert caught.value.status_code == 503


def test_an_answer_with_no_volume_in_it_is_a_failure_not_a_zero(logger, settings):
    """A control with a switch and no volume prints no percentage; 0 would be
    shown as a silent speaker."""

    def switch_only(command, **_):
        stdout = "Simple mixer control 'PCM',0\n  Mono: Playback [on]\n"
        return subprocess.CompletedProcess(command, 0, stdout, "")

    mixer = SpeakerMixer(logger=logger, settings=settings, run=switch_only)

    with pytest.raises(UnavailableError) as caught:
        mixer.get()

    assert caught.value.code is Failure.MIXER_FAILED
