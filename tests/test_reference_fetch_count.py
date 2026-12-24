"""A URL reference clip is fetched once per request, not once per sentence or SSML piece."""
import os
import threading
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from phoonnx.config import AudioPost, SpeakerReference, SynthesisConfig
from phoonnx.voice import TTSVoice, Utterance, _write_wav

URL = "https://example.org/ref.wav"


class _Fetches:
    """Stands in for the download: each fetch writes a fresh 1 s WAV, as the real one does."""

    def __init__(self):
        self.urls = []

    def __call__(self, url):
        self.urls.append(url)
        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        return _write_wav(path, np.full(16000, 0.1, dtype=np.float32), 16000)


def _voice():
    v = TTSVoice.__new__(TTSVoice)
    v.config = MagicMock(sample_rate=22050, engine_params={}, lang_id_map={}, noise_scale=None,
                         length_scale=None, noise_w_scale=None, num_speakers=1)
    v.adapter = MagicMock(PACE_CONTROL=False, takes_symbols=False)
    v.adapter.default_params.return_value = {}
    v.adapter.length_scale_params.return_value = {}
    v.phonetic_spellings = None
    v._sr_engines = {}
    v._sr_lock = threading.Lock()
    v._vc = None
    return v


def _run(call, **patches):
    """Run *call(voice)* with the download counted; each engine call goes through ``_request``."""
    fetches = _Fetches()
    requests = []

    def infer(self, ids, config, *args, **kwargs):
        requests.append(self._request(ids, config))
        return np.full(2000, 0.3, dtype=np.float32), None

    with patch("phoonnx.reference_audio.fetch_reference_audio", fetches), \
            patch.object(TTSVoice, "prepare", side_effect=lambda *a, **k: iter(
                Utterance(f"s{i}", ("a",), (1, 2, 3)) for i in range(5))), \
            patch.object(TTSVoice, "_infer", infer), \
            patch.object(TTSVoice, "frontend", None), \
            patch.object(TTSVoice, "_load_super_resolution", return_value=None):
        call(_voice())
    return fetches.urls, requests


class TestReferenceFetchCount(unittest.TestCase):
    def test_a_url_reference_is_fetched_once_per_request(self):
        config = SynthesisConfig(reference=SpeakerReference(audio=URL))
        urls, requests = _run(lambda v: list(v.synthesize("a. b. c. d. e.", config)))
        self.assertEqual((len(requests), len(urls)), (5, 1))
        self.assertEqual(requests[0].params["reference_audio"][1], 16000)

    def test_an_ssml_document_with_a_vc_reference_fetches_once(self):
        cloner = MagicMock(sample_rate=16000)
        cloner.clone_voice.side_effect = lambda src, ref, dst: _write_wav(
            dst, np.zeros(16000, dtype=np.float32), 16000)
        module = types.ModuleType("voiceclonnx")
        module.VoiceCloner = MagicMock(return_value=cloner)
        config = SynthesisConfig(audio=AudioPost(voice_conversion=SpeakerReference(audio=URL)))
        ssml = "<speak><p>one</p><p>two</p><p>three</p><p>four</p></speak>"
        with patch.dict(sys.modules, {"voiceclonnx": module}):
            urls, requests = _run(lambda v: list(v.synthesize_ssml(ssml, config)))
        self.assertEqual((len(requests) > 1, len(urls)), (True, 1))

    def test_two_requests_fetch_twice(self):
        config = SynthesisConfig(reference=SpeakerReference(audio=URL))

        def twice(voice):
            list(voice.synthesize("a. b.", config))
            list(voice.synthesize("a. b.", config))

        urls, _ = _run(twice)
        self.assertEqual(len(urls), 2)

    def test_a_sample_array_reference_reaches_the_engine(self):
        samples = np.full(8000, 0.2, dtype=np.float32)
        config = SynthesisConfig(reference=SpeakerReference(audio=(samples, 8000)))
        urls, requests = _run(lambda v: list(v.synthesize("a. b.", config)))
        audio, rate = requests[0].params["reference_audio"]
        self.assertEqual((urls, rate, audio.tolist() == samples.tolist()), ([], 8000, True))


if __name__ == "__main__":
    unittest.main()
