"""``<amazon:emotion>``: what it changes, how much, and what it leaves alone."""
import pytest

from phoonnx import audio_fx
from phoonnx.ssml import Piece, parse_ssml
from phoonnx.ssml.manners import EMOTIONS


def _said(attributes: str, before: str = "", after: str = "") -> Piece:
    """The one piece of a document whose words are in an ``<amazon:emotion>`` with *attributes*."""
    (piece,) = parse_ssml(f"<speak>{before}<amazon:emotion {attributes}>words</amazon:emotion>{after}</speak>", "en")
    return piece


def _change(piece: Piece) -> tuple:
    return (piece.text, pytest.approx(piece.pitch), pytest.approx(piece.rate), pytest.approx(piece.volume), piece.effects)


@pytest.mark.parametrize("attributes, pitch, rate, volume, effects", [
    ('name="excited"', 1.5, 1.05, 1.1, ()),
    ('name="Happy" intensity="medium"', 1.5, 1.05, 1.1, ()),
    ('name="excited" intensity="low"', 0.75, 1.05 ** 0.5, 1.1 ** 0.5, ()),
    ('name="excited" intensity="high"', 2.25, 1.05 ** 1.5, 1.1 ** 1.5, ()),
    ('name="excited" intensity="enormous"', 1.5, 1.05, 1.1, ()),
    ('name="laughing"', 1.0, 1.05, 1.0, ()),
    ('name="disappointed"', -0.7, 0.92, 1.0, ()),
    ('name="sad"', 0.5, 0.9, 1.0, ("tremble",)),
    ('name="crying" intensity="high"', 0.75, 0.9 ** 1.5, 1.0, ("tremble",)),
    ('name="angry"', 2.0, 1.03, 1.0, ("shout",)),
    ('name="puzzled"', 0.0, 1.0, 1.0, ()),
    ("", 0.0, 1.0, 1.0, ()),
])
def test_an_emotion_changes_the_voice_by_its_row(attributes, pitch, rate, volume, effects):
    assert _change(_said(attributes)) == ("words", pitch, rate, volume, effects)


def test_an_emotion_adds_to_the_markup_around_it_and_stays_in_the_bounds():
    piece = _said('name="angry"', '<amazon:effect name="shouted"><prosody pitch="+11st" rate="200%">',
                  "</prosody></amazon:effect>")
    assert _change(piece) == ("words", 12.0, 2.0, 1.0, ("shout",))


def test_the_words_after_an_emotion_are_as_before_it():
    pieces = parse_ssml('<speak>One. <amazon:emotion name="sad">Two.</amazon:emotion> Three.</speak>', "en")
    assert [(p.text, p.pitch, p.rate, p.effects) for p in pieces] == [
        ("One.", 0.0, 1.0, ()), ("Two.", 0.5, 0.9, ("tremble",)), ("Three.", 0.0, 1.0, ())]


def test_each_effect_of_an_emotion_exists():
    assert {effect for manner in EMOTIONS.values() for effect in manner.effects} == {"shout", "tremble"}
    assert all(callable(getattr(audio_fx, effect)) for manner in EMOTIONS.values() for effect in manner.effects)
