"""The PAWP-TTS adapter: upstream vocabulary ids, frame expansion, the chunked iSTFT loop, and two pinned voices.

The ids come from ``UNIFIED_PHONEMES`` of PAWP-TTS ``src/pawp_tts/domain/phonology/inventory.py``
at commit 4c61307ecefeb1ea42452f2575fc3f80514c5742.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from phoonnx.engines import detect_engine, get_adapter
from phoonnx.engines.base import AdapterSynthesisRequest
from phoonnx.engines.pawp import HOP_LENGTH, PawpAdapter, SYMBOL_TO_ID, VOCABULARY, expand_frames, hann_istft


def test_vocabulary_ids_are_upstream_ids():
    assert len(VOCABULARY) == 92
    assert {s: SYMBOL_TO_ID[s] for s in ("<bos>", "<eos>", "<wb>", ",", "t̪", "h", "oʊ", "ʌʊ")} == \
        {"<bos>": 1, "<eos>": 2, "<wb>": 5, ",": 8, "t̪": 23, "h": 67, "oʊ": 85, "ʌʊ": 91}


def test_selected_by_name_and_by_encoder_inputs():
    assert isinstance(get_adapter("pawp"), PawpAdapter)
    assert isinstance(detect_engine(config={"engine": "pawp"}), PawpAdapter)
    session = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name=n) for n in
                                                  ("phoneme_ids", "lang_ids", "stress_ids", "boundary_flags")])
    assert PawpAdapter.detect(session=session)


def test_expand_frames_rounds_durations_and_adds_the_progress_term():
    enc_h = np.array([[[1.0, 0.0], [0.0, 10.0]]], dtype=np.float32)
    durations = np.array([[0.2, 2.6]], dtype=np.float32)  # rounds to 0 -> at least 1, and 3
    weight = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    bias = np.array([0.5, -0.5], dtype=np.float32)
    frames = expand_frames(enc_h, durations, weight, bias)
    # token 0, one frame: progress (0/1, 0/1); token 1, three frames: (k/3, (2-k)/3)
    expected = [[1.5, -0.5], [0.5, 10 - 0.5 + 2 / 3], [0.5 + 1 / 3, 10 - 0.5 + 1 / 3], [0.5 + 2 / 3, 10 - 0.5]]
    np.testing.assert_allclose(frames[0], expected, rtol=1e-6)


def test_hann_istft_inverts_a_centered_stft():
    n_fft, hop = 512, 240
    rng = np.random.default_rng(0)
    signal = rng.standard_normal(hop * 20).astype(np.float32)
    window = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    padded = np.pad(signal, n_fft // 2, mode="reflect")
    n_frames = 1 + (len(padded) - n_fft) // hop
    spectra = np.stack([np.fft.rfft(padded[t * hop:t * hop + n_fft] * window) for t in range(n_frames)], axis=1)
    audio = hann_istft(spectra.real, spectra.imag, n_fft, hop, window)
    np.testing.assert_allclose(audio, signal[:len(audio)], atol=1e-4)
    assert len(audio) == (n_frames - 1) * hop


class FakeEncoder:
    def __init__(self, durations):
        self.durations, self.feeds = durations, None

    def run(self, _, feeds):
        self.feeds = feeds
        n = feeds["phoneme_ids"].shape[1]
        return [np.ones((1, n, 4), dtype=np.float32), np.array([self.durations], dtype=np.float32)]


class FakeDecoder:
    def __init__(self):
        self.windows = []

    def run(self, _, feeds):
        frames = feeds["frame_h"].shape[1]
        self.windows.append(frames)
        spec = np.zeros((1, 257, frames), dtype=np.float32)
        spec[:, 0, :] = 1.0
        return [None, spec, np.zeros_like(spec)]


def fake_adapter():
    adapter = PawpAdapter()
    adapter.decoder = FakeDecoder()
    adapter.progress_weight = np.zeros((4, 2), dtype=np.float32)
    adapter.progress_bias = np.zeros(4, dtype=np.float32)
    adapter.n_fft = 512
    adapter.window = np.hanning(513)[:-1].astype(np.float32)
    return adapter


def test_feeds_and_chunked_decode():
    adapter = fake_adapter()
    encoder = FakeEncoder([10.0, 20.0, 9.8])  # 1.04x: 10.4, 20.8, 10.192 -> 10 + 21 + 10 = 41 frames
    flags = [[1.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 1.0]]
    request = AdapterSynthesisRequest(
        phoneme_ids=np.array([[1, 67, 2]], dtype=np.int64), phoneme_lengths=np.array([3]),
        language_ids=np.array([[0, 1, 0]]), stress=np.array([[0, 1, 0]]),
        params={"length_scale": 1.04, "boundary_flags": flags})
    parts = [p.audio for p in adapter.synthesize_stream(request, encoder)]

    feeds = encoder.feeds
    assert sorted(feeds) == ["boundary_flags", "lang_ids", "phoneme_ids", "stress_ids"]
    assert feeds["boundary_flags"].dtype == np.float32 and feeds["boundary_flags"].shape == (1, 3, 4)
    assert feeds["lang_ids"].tolist() == [[0, 1, 0]] and feeds["stress_ids"].dtype == np.int64
    # chunks [0,3) [3,35) [35,41): windows [0,14), [0,41) clipped, [11,41)
    assert adapter.decoder.windows == [14, 41, 30]
    pad = 1920  # 80 ms at 24 kHz
    assert len(parts[0]) == len(parts[-1]) == pad and not parts[0].any()
    # every chunk but the last gives its frames of hop samples; the last one frame fewer
    assert [len(p) for p in parts[1:-1]] == [3 * HOP_LENGTH, 32 * HOP_LENGTH, 5 * HOP_LENGTH]
    audio = adapter.synthesize(request, encoder).audio
    assert len(audio) == 2 * pad + 40 * HOP_LENGTH


def test_read_text_gives_ids_streams_and_flags_per_sentence():
    token = SimpleNamespace
    tokens = [token(phone="<bos>", lang="shared", stress=0, is_word_start=True, is_word_end=True,
                    is_syllable_start=False, is_phrase_break=False),
              token(phone="h", lang="en", stress=4, is_word_start=True, is_word_end=False,
                    is_syllable_start=True, is_phrase_break=False),
              token(phone="n̪", lang="ne", stress=1, is_word_start=False, is_word_end=True,
                    is_syllable_start=False, is_phrase_break=True),
              token(phone="<eos>", lang="shared", stress=0, is_word_start=False, is_word_end=False,
                    is_syllable_start=False, is_phrase_break=False)]
    seen = []
    voice = SimpleNamespace(
        frontend=SimpleNamespace(prepare=lambda text, stages: text),
        config=SimpleNamespace(lang_code="ne"),
        phonemizer=SimpleNamespace(phonemize_tokens=lambda text, lang: seen.append((text, lang)) or tokens))
    utterances = list(PawpAdapter().read_text("One. Two.", voice, None, None))
    assert seen == [("One.", "ne"), ("Two.", "ne")]
    u = utterances[0]
    assert u.ids == (1, 67, 46, 2)
    assert u.streams == {"language_ids": [0, 1, 2, 0], "stress": [0, 3, 1, 0]}
    assert u.params["boundary_flags"][1] == [1.0, 0.0, 1.0, 0.0]
    assert u.params["boundary_flags"][2] == [0.0, 1.0, 0.0, 1.0]


@pytest.mark.parametrize("voice_id,text", [
    ("pawp-tts-300k/en", "The weather is nice today, and the sky is clear."),
    ("pawp-tts-300k/ne", "आज मौसम राम्रो छ।"),
])
def test_pinned_300k_voice_synthesizes(voice_id, text, tmp_path):
    from phoonnx.model_manager import TTSModelManager
    manager = TTSModelManager(cache_path=str(tmp_path / "voices.json"))
    manager.merge_default_voices()
    voice = manager.get_voice(voice_id).load()
    assert voice.config.sample_rate == 24000
    audio = np.concatenate([chunk.audio_float_array for chunk in voice.synthesize(text)])
    assert audio.size and np.isfinite(audio).all() and np.abs(audio).max() > 0.01
    seconds = audio.size / 24000
    assert 0.8 < seconds < 8.0
