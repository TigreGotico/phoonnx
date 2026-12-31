"""Work that depends only on the call runs once per call, not once per sentence chunk.

The voice reads letters and the adapter only records its requests, so no model runs.
"""
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from phoonnx.config import SpeakerReference, SynthesisConfig, VoiceConfig
from phoonnx.engines.base import AdapterSynthesisRequest, AdapterSynthesisResult
from phoonnx.engines.vits import VitsAdapter
from phoonnx.reading import prompt_token_ids
from phoonnx.voice import TTSVoice
from tests.runtime.test_prepare_render import CONFIG

TEXT = "Hi there. Who is it? It is me."


class _Recorder(VitsAdapter):
    def __init__(self):
        super().__init__()
        self.requests = []

    def synthesize(self, request, session):
        self.requests.append(request)
        return AdapterSynthesisResult(audio=np.zeros(4, dtype=np.float32))


def _voice():
    return TTSVoice(config=VoiceConfig.from_dict(dict(CONFIG)), session=object(), adapter=_Recorder())


class TestReferenceTranscriptionOncePerCall(unittest.TestCase):
    def _count(self, call):
        voice = _voice()
        config = SynthesisConfig(reference=SpeakerReference(text="A reference clip"))
        with patch("phoonnx.reading.prompt_token_ids", autospec=True,
                   side_effect=prompt_token_ids) as tokens:
            chunks = list(call(voice, config))
        self.assertEqual(len(chunks), 3)
        return tokens.call_count, voice.adapter.requests

    def test_synthesize_phonemizes_the_reference_once(self):
        calls, requests = self._count(lambda v, c: v.synthesize(TEXT, c))
        self.assertEqual(calls, 1)
        self.assertEqual([r.params["speaker_reference_text"] for r in requests],
                         ["A reference clip"] * 3)

    def test_stream_phonemizes_the_reference_once(self):
        calls, requests = self._count(lambda v, c: v.stream(TEXT, c))
        self.assertEqual(calls, 1)
        self.assertEqual(len({tuple(r.params["prompt_tokens"]) for r in requests}), 1)

    def test_a_param_of_the_utterance_wins_over_the_reference(self):
        voice = _voice()
        utterance = replace(next(voice.prepare("Hi there.")), params={"speaker_reference_text": "from the utterance"})
        voice.render(utterance, SynthesisConfig(reference=SpeakerReference(text="A reference clip")))
        self.assertEqual(voice.adapter.requests[0].params["speaker_reference_text"], "from the utterance")

    def test_interleaved_calls_keep_their_own_reference(self):
        voice = _voice()
        first = voice.synthesize(TEXT, SynthesisConfig(reference=SpeakerReference(text="ab")))
        second = voice.synthesize(TEXT, SynthesisConfig(reference=SpeakerReference(text="xyz")))
        for _ in range(3):
            next(first)
            next(second)
        texts = [r.params["speaker_reference_text"] for r in voice.adapter.requests]
        self.assertEqual(texts, ["ab", "xyz"] * 3)
        tokens = [len(r.params["prompt_tokens"]) for r in voice.adapter.requests]
        self.assertNotEqual(tokens[0], tokens[1])
        self.assertEqual(tokens[0::2], [tokens[0]] * 3)
        self.assertEqual(tokens[1::2], [tokens[1]] * 3)

    def test_a_call_without_reference_has_no_reference_params(self):
        voice = _voice()
        list(voice.synthesize(TEXT, SynthesisConfig()))
        for request in voice.adapter.requests:
            self.assertFalse({"prompt_tokens", "speaker_reference_text", "reference_audio"}
                             & set(request.params))


class _Session:
    def __init__(self, names):
        self.walks = 0
        self._inputs = [SimpleNamespace(name=n, shape=[1, 3] if n == "scales" else [1])
                        for n in names]

    def get_inputs(self):
        self.walks += 1
        return self._inputs


class TestVitsReadsTheGraphInputsOnce(unittest.TestCase):
    def test_one_walk_per_feed_dict(self):
        session = _Session(["input", "input_lengths", "scales"])
        request = AdapterSynthesisRequest(phoneme_ids=np.array([[1, 2, 3]], dtype=np.int64),
                                          phoneme_lengths=np.array([3], dtype=np.int64))
        feed = VitsAdapter().build_feed_dict(request, session)
        self.assertEqual(session.walks, 1)
        self.assertEqual(sorted(feed), ["input", "input_lengths", "scales"])
        self.assertEqual(feed["scales"].shape, (1, 3))


if __name__ == "__main__":
    unittest.main()
