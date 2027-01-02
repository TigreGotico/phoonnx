"""SSML for phoonnx: markup read into pieces a voice can speak one after another.

Supported: pauses (``<break>``, ``<p>``, ``<s>``); pace, level and pitch (``<prosody rate volume
pitch>``, ``<emphasis>``); another language (``<lang>``); how to read a run of text
(``<say-as interpret-as=...>``, which the voice's text frontend reads, and ``expletive``, a
bleep), ``<sub>`` and phonemes (``<phoneme>`` in IPA or X-SAMPA,
which phoonnx reads as ``[[ ... ]]``); ``<mark>`` events; and Amazon's extensions
(``<amazon:effect name="whispered|shouted|drc">``, ``phonation="soft"``, ``vocal-tract-length``,
``<amazon:emotion name="excited|happy|laughing|disappointed|sad|crying|angry">``, ``<amazon:auto-breaths>``, ``<amazon:breath>``). Each piece is some text, the language to say it
in, how fast (a divisor of the voice's length scale), how loud (a multiplier on the samples), its
pitch shift in semitones, the effects to apply, and how long a silence comes before it. Pitch and
effects are applied to the finished samples (see :mod:`phoonnx.audio_fx`). Anything unknown is
read as plain text, never as tags.

A document that does not parse is read as its text with the tags taken out: a typo in the
markup costs its pauses, not the reply. Values are bounded (a minute of silence is a hang, a
run of digits is not a number), and markup is only recognised inside a ``<speak>``, because
``<p>`` and ``<s>`` are also HTML and an answer about HTML is words.
"""
from phoonnx.ssml.lenient import strip_ssml
from phoonnx.ssml.pieces import Piece
from phoonnx.ssml.reader import SUPPORTED_TAGS, looks_like_ssml, parse_ssml

__all__ = ["SUPPORTED_TAGS", "Piece", "looks_like_ssml", "parse_ssml", "strip_ssml"]
