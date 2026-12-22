"""Adapter for the folded PAWP-TTS ONNX graphs.

PAWP-TTS (Firoj Paudel, https://github.com/Firojpaudel/PAWP_TTS, code Apache-2.0;
weights ``Firoj112/pawp-tts-300k`` and ``Firoj112/pawp-tts-1.5m``, CC-BY-4.0) is a
small English and Nepali model with an iSTFT waveform head at 24 kHz. Each model
repo has one folded graph pair for each language::

    pawp_<lang>_encoder_dur.onnx   phoneme_ids, lang_ids, stress_ids (int64, [1, N]),
                                   boundary_flags (float32, [1, N, 4])
                                   -> enc_h [1, N, D], durations [1, N] (frames)
    pawp_<lang>_frame_decoder.onnx frame_h [1, F, D] -> mel, real_spec, imag_spec [1, B, F]
    pawp_<lang>_progress.npz       weight [D, 2], bias [D] of the progress projection

The encoder graph is the voice's ``session``. ``decoder_path`` and ``progress_path``
in ``engine_params`` name the other two files. The frontend is the ``pawp`` phonemizer
of scriptconv-copyleft, which gives each token its language, stress and four boundary
flags.

The synthesis follows ``tools/open_tts_leaderboard/pawp_tts/run_eval.py`` of upstream
commit 4c61307ecefeb1ea42452f2575fc3f80514c5742: the durations are scaled by the
pacing factor (``length_scale``, 1.04 by default), each token's encoder state is
repeated for its frames plus a progress term, the decoder reads the frames in chunks
of 3 and then 32 with a halo of 24 frames before and 11 after, and each chunk goes
through a Hann-window inverse STFT. 80 ms of silence goes before and after the audio.
"""
from typing import Any, Dict, Iterator, List, Optional

import numpy as np
import onnxruntime
from quebra_frases import span_indexed_sentence_tokenize

from phoonnx.engines.base import AdapterSynthesisRequest, AdapterSynthesisResult, BaseOnnxAdapter
from phoonnx.providers import make_session

SAMPLE_RATE = 24000
HOP_LENGTH = 240  # ``hop_length`` in config.yaml of both model repos
PAD_SECONDS = 0.08
FIRST_CHUNK_FRAMES, CHUNK_FRAMES = 3, 32
LEFT_HALO, RIGHT_HALO = 24, 11

#: ``UNIFIED_PHONEMES`` of ``src/pawp_tts/domain/phonology/inventory.py``: a symbol's index is its id.
VOCABULARY = (
    "<pad>", "<bos>", "<eos>", "<unk>", "<sp>", "<wb>", "<sb>", "<pb>",
    ",", ".", "?", "!", ":", "-",
    "ˈ", "ˌ", "ː", "̃", "̤",
    "k", "kʰ", "ɡ", "ɡʱ", "t̪", "t̪ʰ", "d̪", "d̪ʱ", "ʈ", "ʈʰ", "ɖ", "ɖʱ", "p", "pʰ", "b", "bʱ",
    "t", "d", "ts", "tsʰ", "dz", "dzʱ", "tʃ", "dʒ", "ŋ", "ɲ", "ɳ", "n̪", "n", "m", "ɽ", "ɽʱ",
    "r", "ɾ", "ɹ", "l", "ʋ", "w", "j", "s", "z", "ʃ", "ʒ", "f", "v", "θ", "ð", "ɦ", "h",
    "i", "ɪ", "e", "ɛ", "æ", "a", "ɑ", "ʌ", "ə", "ɔ", "o", "ʊ", "u", "ɜ",
    "aɪ", "aʊ", "eɪ", "oʊ", "ɔɪ", "ɪə", "eə", "ʊə", "ʌɪ", "ʌʊ",
)
SYMBOL_TO_ID = {symbol: index for index, symbol in enumerate(VOCABULARY)}
UNK = SYMBOL_TO_ID["<unk>"]
LANGUAGE_IDS = {"shared": 0, "en": 1, "ne": 2}


def hann_istft(real: np.ndarray, imag: np.ndarray, n_fft: int, hop_length: int,
               window: np.ndarray) -> np.ndarray:
    """The inverse STFT of ``torch.istft(..., center=True)`` for spectra of shape [B, F]."""
    n_frames = real.shape[1]
    if n_frames <= 0:
        return np.zeros(0, dtype=np.float32)
    frames = np.fft.irfft(real.astype(np.float32) + 1j * imag.astype(np.float32),
                          n=n_fft, axis=0).astype(np.float32)
    frames *= window[:, None]
    raw_len = (n_frames - 1) * hop_length + n_fft
    audio = np.zeros(raw_len, dtype=np.float32)
    envelope = np.zeros(raw_len, dtype=np.float32)
    window_sq = window * window
    for t in range(n_frames):
        offset = t * hop_length
        audio[offset:offset + n_fft] += frames[:, t]
        envelope[offset:offset + n_fft] += window_sq
    nonzero = envelope > 1e-8
    audio[nonzero] /= envelope[nonzero]
    pad = n_fft // 2
    if raw_len <= 2 * pad:
        return np.zeros(0, dtype=np.float32)
    return audio[pad:raw_len - pad]


def expand_frames(enc_h: np.ndarray, durations: np.ndarray, weight: np.ndarray,
                  bias: np.ndarray) -> np.ndarray:
    """The frame states [1, F, D]: each token's state for its frames, plus the progress term."""
    counts = np.maximum(np.round(durations[0]).astype(np.int64), 1)
    expanded = np.repeat(enc_h[0], counts, axis=0)
    progress = np.concatenate([
        np.stack([np.arange(d, dtype=np.float32) / d, (d - 1 - np.arange(d, dtype=np.float32)) / d], axis=-1)
        for d in counts])
    return (expanded + (progress @ weight.T + bias))[None].astype(np.float32)


class PawpAdapter(BaseOnnxAdapter):
    """Adapter for the folded PAWP-TTS encoder, frame decoder and progress projection."""

    READS_TEXT = True
    takes_symbols = False

    def __init__(self):
        self.decoder: Optional[onnxruntime.InferenceSession] = None
        self.progress_weight: Optional[np.ndarray] = None
        self.progress_bias: Optional[np.ndarray] = None
        self.n_fft: int = 0
        self.window: Optional[np.ndarray] = None

    def default_params(self) -> Dict[str, float]:
        return {"length_scale": 1.04}

    def configure(self, voice_config: Any) -> None:
        ep = voice_config.engine_params
        if self.decoder is None and ep.get("decoder_path"):
            self.decoder = make_session(ep["decoder_path"], providers=ep.get("providers"),
                                        threads=ep.get("threads"))
            bins = self.decoder.get_outputs()[1].shape[1]
            self.n_fft = 2 * (bins - 1)
            self.window = np.hanning(self.n_fft + 1)[:-1].astype(np.float32)
        if self.progress_weight is None and ep.get("progress_path"):
            with np.load(ep["progress_path"]) as progress:
                self.progress_weight = progress["weight"].astype(np.float32)
                self.progress_bias = progress["bias"].astype(np.float32)

    def read_text(self, text: str, voice: Any, config: Any, stages: Any) -> Iterator[Any]:
        """One utterance per sentence, with the language, stress and boundary flags of each token."""
        from phoonnx.encoders import Utterance
        staged = voice.frontend.prepare(text, stages)
        lang = voice.config.lang_code
        for _, _, sentence in span_indexed_sentence_tokenize(staged):
            tokens = voice.phonemizer.phonemize_tokens(sentence, lang)
            if len(tokens) <= 2:  # <bos> and <eos> only
                continue
            yield Utterance(
                text=sentence,
                symbols=tuple(t.phone for t in tokens),
                ids=tuple(SYMBOL_TO_ID.get(t.phone, UNK) for t in tokens),
                streams={"language_ids": [LANGUAGE_IDS[t.lang] for t in tokens],
                         "stress": [min(t.stress, 3) for t in tokens]},
                params={"boundary_flags": [[float(t.is_word_start), float(t.is_word_end),
                                            float(t.is_syllable_start), float(t.is_phrase_break)]
                                           for t in tokens]})

    def build_feed_dict(self, request: AdapterSynthesisRequest,
                        session: onnxruntime.InferenceSession) -> Dict[str, np.ndarray]:
        n = request.phoneme_ids.shape[1]
        zeros = np.zeros((1, n), dtype=np.int64)
        flags = request.params.get("boundary_flags")
        return {
            "phoneme_ids": request.phoneme_ids.astype(np.int64),
            "lang_ids": request.language_ids.astype(np.int64) if request.language_ids is not None else zeros,
            "stress_ids": request.stress.astype(np.int64) if request.stress is not None else zeros,
            "boundary_flags": (np.array([flags], dtype=np.float32) if flags is not None
                               else np.zeros((1, n, 4), dtype=np.float32)),
        }

    def parse_outputs(self, outputs: List[np.ndarray], request: AdapterSynthesisRequest,
                      output_names: Optional[List[str]] = None) -> AdapterSynthesisResult:
        raise NotImplementedError("PAWP-TTS synthesizes through synthesize_stream")

    def _frames(self, request: AdapterSynthesisRequest, session: onnxruntime.InferenceSession) -> np.ndarray:
        if self.decoder is None or self.progress_weight is None:
            raise RuntimeError("PAWP-TTS voice missing decoder_path or progress_path in engine_params")
        enc_h, durations = session.run(None, self.build_feed_dict(request, session))
        durations = durations * float(request.params.get("length_scale", 1.04))
        return expand_frames(enc_h, durations, self.progress_weight, self.progress_bias)

    def _chunks(self, frame_h: np.ndarray) -> Iterator[np.ndarray]:
        """The audio of *frame_h*, decoded a chunk of frames at a time with a halo on each side."""
        total = frame_h.shape[1]
        cursor = step = 0
        while cursor < total:
            end = min(cursor + (FIRST_CHUNK_FRAMES if step == 0 else CHUNK_FRAMES), total)
            w_start, w_end = max(0, cursor - LEFT_HALO), min(total, end + RIGHT_HALO)
            _, real, imag = self.decoder.run(None, {"frame_h": frame_h[:, w_start:w_end, :]})
            pad_l, pad_r = min(2, cursor - w_start), min(2, w_end - end)
            rel_l, rel_r = cursor - w_start, end - w_start
            audio = hann_istft(real[0][:, rel_l - pad_l:rel_r + pad_r], imag[0][:, rel_l - pad_l:rel_r + pad_r],
                               self.n_fft, HOP_LENGTH, self.window)
            trim = pad_l * HOP_LENGTH
            target = (end - cursor) * HOP_LENGTH if end < total else max((end - cursor - 1) * HOP_LENGTH, 0)
            if len(audio) >= trim + target and target > 0:
                yield audio[trim:trim + target]
            elif len(audio) > trim:
                yield audio[trim:]
            cursor = end
            step += 1

    def synthesize_stream(self, request: AdapterSynthesisRequest,
                          session: onnxruntime.InferenceSession) -> Iterator[AdapterSynthesisResult]:
        silence = np.zeros(int(SAMPLE_RATE * PAD_SECONDS), dtype=np.float32)
        yield AdapterSynthesisResult(audio=silence)
        for audio in self._chunks(self._frames(request, session)):
            yield AdapterSynthesisResult(audio=audio.astype(np.float32))
        yield AdapterSynthesisResult(audio=silence)

    def synthesize(self, request: AdapterSynthesisRequest,
                   session: onnxruntime.InferenceSession) -> AdapterSynthesisResult:
        parts = [part.audio for part in self.synthesize_stream(request, session)]
        return AdapterSynthesisResult(audio=np.concatenate(parts).astype(np.float32))

    @staticmethod
    def detect(config: Optional[Dict[str, Any]] = None,
               session: Optional[onnxruntime.InferenceSession] = None) -> bool:
        if config is not None and config.get("engine") == "pawp":
            return True
        if session is not None:
            inputs = {inp.name for inp in session.get_inputs()}
            return {"phoneme_ids", "lang_ids", "stress_ids", "boundary_flags"} <= inputs
        return False
