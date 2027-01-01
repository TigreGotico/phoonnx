"""The alignments of a voice with ``final_marks`` show the mark of the text, and lose no sample."""
from types import SimpleNamespace

import numpy as np
import pytest

from phoonnx.alignment import as_written, fold_alignments
from phoonnx.config import VoiceConfig
from phoonnx.encoders import SymbolEncoder, Utterance
from phoonnx.engines import get_adapter
from phoonnx.voice import TTSVoice

IDS = {"_": [0], "^": [1], "$": [2], "a": [3], ",": [4], ".": [5], "!": [6]}


def _config(**extra):
    return VoiceConfig.from_dict({
        "phoonnx_version": "1.0", "engine": "phoonnx", "phoneme_type": "unicode", "alphabet": "unicode",
        "lang_code": "en-US", "audio": {"sample_rate": 16000}, "num_symbols": 16, "phoneme_id_map": IDS,
        "final_marks": {"!": ".!"}, **extra})


def _shown(config, symbols, streams=None):
    """``(alignments, samples)`` of *symbols*, where the nth id of the call lasts ``2 ** n`` samples."""
    utterance, = SymbolEncoder(None, config.tokenizer, config.final_marks).encode_symbols(symbols, None)
    if streams:
        utterance = Utterance(text=None, symbols=utterance.symbols, ids=utterance.ids, streams=streams)
    samples = 2 ** np.arange(len(utterance.ids))
    folded = fold_alignments(list(utterance.ids), samples, config.tokenizer)
    return as_written(folded, utterance, config), folded, int(samples.sum())


@pytest.mark.parametrize("extra, shown", [
    ({}, "a,a!"),
    ({"phoneme_id_map": {**IDS, ".": [5, 7]}}, "a,a!"),  # a mark with two ids
    ({"add_blank_word": True, "blank_at_end": True, "blank_word": "#", "phoneme_id_map": {**IDS, "#": [7]}}, "a,a!#"),
], ids=["one id", "two ids", "a word blank after the mark"])
def test_the_two_symbols_are_shown_as_the_mark_of_the_text(extra, shown):
    alignments, folded, samples = _shown(_config(**extra), "a,a!")
    assert "".join(alignment.phoneme for alignment in alignments) == shown
    assert len(folded) > len(shown)
    assert sum(alignment.num_samples for alignment in alignments) == samples
    assert alignments[:3] == folded[:3]  # the sounds before the mark keep their samples


@pytest.mark.parametrize("symbols", ["a,a.", "a,a", "a!a"])
def test_a_text_with_no_such_mark_at_its_end_keeps_its_alignments(symbols):
    alignments, folded, _ = _shown(_config(), symbols)
    assert alignments == folded


def test_a_call_with_side_streams_keeps_its_alignments():
    """Its mark was not changed, so there is nothing to put back."""
    alignments, folded, _ = _shown(_config(), "a!", streams={"stress": [0, 0]})
    assert alignments == folded


def test_a_voice_shows_the_mark_of_the_text_in_the_chunks_of_a_call():
    class Session:
        def get_inputs(self):
            return [SimpleNamespace(name=name, shape=[1]) for name in ("input", "input_lengths", "scales")]

        def get_outputs(self):
            return [SimpleNamespace(name="output"), SimpleNamespace(name="durations")]

        def run(self, _outputs, feed):
            frames = np.arange(1, feed["input"].shape[1] + 1, dtype=np.float32)
            return [np.zeros((1, 1, int(frames.sum())), np.float32), frames[None, None]]

    voice = TTSVoice(session=Session(), config=_config(hop_length=1, keep_punctuation=True), adapter=get_adapter("vits"))
    chunk, = voice.synthesize("aa!", include_alignments=True)
    assert [alignment.phoneme for alignment in chunk.phoneme_alignments] == ["a", "a", "!"]
    assert sum(alignment.num_samples for alignment in chunk.phoneme_alignments) == len(chunk.audio_float_array)


def test_no_alignments_stay_none():
    assert as_written(None, Utterance(text=None, symbols=("a", "!"), ids=(3, 6)), _config()) is None
