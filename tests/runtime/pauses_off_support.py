"""What ``prepare``, ``synthesize``, ``stream`` and ``synthesize_ssml`` give for a text with line breaks and blank lines.

``tests/fixtures/pauses_off.json`` is the output of :func:`record` on the code without ``phoonnx.pauses``. The text goes
through the real frontend. The engine is a double that gives one level for each id, in parts for ``stream``.
"""
import hashlib
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

from phoonnx.audio import AudioChunk
from phoonnx.config import AudioPost, SynthesisConfig, VoiceConfig
from phoonnx.engines.base import AdapterSynthesisResult
from phoonnx.engines.vits import VitsAdapter
from phoonnx.voice import TTSVoice

LETTERS = " abcdefghijklmnopqrstuvwxyz.,;:?!\n"
CONFIG = {"phoonnx_version": "1.0", "engine": "phoonnx", "phoneme_type": "unicode", "alphabet": "unicode",
          "lang_code": "en-US", "audio": {"sample_rate": 16000}, "num_symbols": 64, "keep_punctuation": True,
          "phoneme_id_map": {"_": [0], "^": [1], "$": [2], **{c: [i + 3] for i, c in enumerate(LETTERS)}}}
TEXTS = {"list": "Milk\nEggs\nBread", "blank line": "One title\n\nThe first line, with a mark.\n\nThe second",
         "plain": "Hi there. Who is it? ... well"}
DOCUMENTS = {"blank lines": "<speak>first line\n\nsecond line\n\nthird</speak>",
             "tags": "<speak>one. <mark name='m'/>two\n\n<emphasis>three</emphasis>, four<break time='300ms'/>. Five</speak>",
             "paragraphs": "<speak><p>one</p>\n\n<p>two</p></speak>"}


class LevelAdapter(VitsAdapter):
    """40 samples for each id, at the level of the id. The stream gives them in parts of ten ids."""

    def _audio(self, request: Any) -> np.ndarray:
        return np.repeat(request.phoneme_ids[0].astype(np.float32) / 64, 40)

    def synthesize(self, request: Any, session: Any) -> AdapterSynthesisResult:
        return AdapterSynthesisResult(audio=self._audio(request))

    def synthesize_stream(self, request: Any, session: Any) -> Iterable[AdapterSynthesisResult]:
        audio = self._audio(request)
        for start in range(0, len(audio), 400):
            yield AdapterSynthesisResult(audio=audio[start:start + 400])


def voice() -> TTSVoice:
    return TTSVoice(config=VoiceConfig.from_dict(dict(CONFIG)), session=None, adapter=LevelAdapter())


def _chunks(chunks: Iterable[AudioChunk]) -> List[Any]:
    return [[len(c.audio_float_array), hashlib.sha256(np.asarray(c.audio_float_array, dtype="<f4").tobytes()).hexdigest()[:16]]
            for c in chunks]


def record(pauses: Optional[str] = None) -> Dict[str, Any]:
    """The ids, the samples and the chunks of each text and document."""
    config = SynthesisConfig(audio=AudioPost(normalize=False, **({} if pauses is None else {"pauses": pauses})))
    out: Dict[str, Any] = {}
    for name, text in TEXTS.items():
        out[name] = {"ids": [list(u.ids) for u in voice().prepare(text, config)],
                     "synthesize": _chunks(voice().synthesize(text, config)),
                     "stream": _chunks(voice().stream(text, config))}
    for name, ssml in DOCUMENTS.items():
        marks: List[Any] = []
        chunks = _chunks(voice().synthesize_ssml(ssml, config, on_mark=lambda *mark: marks.append(list(mark))))
        out[name] = {"chunks": chunks, "marks": marks}
    return out
