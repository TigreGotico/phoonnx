"""Tests for the GlowTTS (Larynx) inference adapter + config bridge."""
import numpy as np
import pytest

from phoonnx.engines import get_adapter, detect_engine
from phoonnx.engines.base import AdapterSynthesisRequest
from phoonnx.engines.glowtts import GlowTTSAdapter
from phoonnx.engines.glowtts_config import voice_config_from_larynx, voice_config_from_coqui
from phoonnx.engines.vocoders import build_vocoder, list_vocoders
from phoonnx.engines.vocoders.base import BaseVocoder
from phoonnx.engines.vocoders.griffinlim import GriffinLimVocoder
from phoonnx.config import Engine, VoiceConfig, PhonemeType, Alphabet


class _Named:
    def __init__(self, name): self.name = name
    @property
    def shape(self): return self._shape
    @shape.setter
    def shape(self, v): self._shape = v


class DummySession:
    def __init__(self, input_names, out_shapes):
        self._inputs = [_Named(n) for n in input_names]
        self._outputs = []
        for n, sh in out_shapes:
            o = _Named(n); o.shape = sh; self._outputs.append(o)
    def get_inputs(self): return self._inputs
    def get_outputs(self): return self._outputs


class FakeVocoder(BaseVocoder):
    def __init__(self): super().__init__(); self.calls = []
    def mel_to_audio(self, mel, denoise=False):
        self.calls.append(mel.shape); return np.ones(mel.shape[-1] * 256, dtype=np.float32)


GLOW_SESSION = DummySession(["input", "input_lengths", "scales"],
                            [("output", ["b", "t", 322]), ("3453", [1, 80, 322])])


def _req(n=5, spk=None, **params):
    return AdapterSynthesisRequest(
        phoneme_ids=np.arange(1, n + 1, dtype=np.int64)[None, :],
        phoneme_lengths=np.array([n], dtype=np.int64),
        speaker_id=spk, language_id=None, params=params)


def test_registered():
    assert isinstance(get_adapter("glowtts"), GlowTTSAdapter)


def test_detect_by_session_mel_output():
    assert GlowTTSAdapter.detect(session=GLOW_SESSION) is True
    assert isinstance(detect_engine(session=GLOW_SESSION), GlowTTSAdapter)


def test_detect_not_plain_vits():
    s = DummySession(["input", "input_lengths", "scales"], [("output", ["b", 1, "t"])])
    assert GlowTTSAdapter.detect(session=s) is False  # waveform output, not mel


def test_build_feed_dict_two_scales():
    feed = GlowTTSAdapter().build_feed_dict(_req(noise_scale=0.6, length_scale=1.1), GLOW_SESSION)
    assert set(feed) == {"input", "input_lengths", "scales"}
    assert feed["scales"] == pytest.approx([0.6, 1.1])  # noise, length (no noise_w)


def test_parse_outputs_picks_mel_by_shape_and_vocodes():
    adapter = GlowTTSAdapter(vocoder=FakeVocoder())
    # Larynx emits an extra non-mel output; the [1,80,T] one must be chosen
    mel = np.zeros((1, 80, 7), np.float32)
    other = np.zeros((1, 7, 322), np.float32)
    adapter.parse_outputs([other, mel], _req())
    assert adapter.vocoder.calls[0] == (1, 80, 7)


def test_without_vocoder_raises():
    with pytest.raises(RuntimeError, match="vocoder"):
        GlowTTSAdapter().parse_outputs([np.zeros((1, 80, 4), np.float32)], _req())


# --- phoneme alignment (durations) ---------------------------------------

def test_parse_outputs_no_durations_by_default():
    """Standard Larynx/Coqui exports don't expose durations as an output."""
    adapter = GlowTTSAdapter(vocoder=FakeVocoder())
    mel = np.zeros((1, 80, 7), np.float32)
    other = np.zeros((1, 7, 322), np.float32)
    res = adapter.parse_outputs([other, mel], _req(), output_names=["3453", "output"])
    assert "phoneme_id_samples" not in res.extras


def test_parse_outputs_picks_up_named_durations():
    adapter = GlowTTSAdapter(vocoder=FakeVocoder())
    mel = np.zeros((1, 80, 7), np.float32)
    durs = np.array([[1, 2, 3, 4, 5]], dtype=np.float32)
    res = adapter.parse_outputs(
        [mel, durs], _req(n=5), output_names=["output", "w_ceil"]
    )
    np.testing.assert_array_equal(res.extras["phoneme_id_samples"], [1, 2, 3, 4, 5])


def test_parse_outputs_does_not_match_logw_as_duration():
    """"logw" is log-domain and never transformed by _find_duration_output;
    it must not be in DURATION_OUTPUT_NAMES or raw log values would be used
    directly as sample-count durations."""
    assert "logw" not in GlowTTSAdapter.DURATION_OUTPUT_NAMES
    adapter = GlowTTSAdapter(vocoder=FakeVocoder())
    mel = np.zeros((1, 80, 7), np.float32)
    logw = np.array([[-0.1, -0.2, -0.3, -0.4, -0.5]], dtype=np.float32)
    res = adapter.parse_outputs(
        [mel, logw], _req(n=5), output_names=["output", "logw"]
    )
    assert "phoneme_id_samples" not in res.extras


def test_default_params():
    assert GlowTTSAdapter().default_params() == {"noise_scale": 0.667, "length_scale": 1.0}


LARYNX_PHONEMES = "0 _\n1 |\n2 ‖\n3 #\n4 ˈ\n5 a\n6 b\n"


def test_config_bridge():
    cfg = {"audio": {"sample_rate": 22050}, "model": {"num_symbols": 7, "n_speakers": 1}}
    vc = voice_config_from_larynx(cfg, LARYNX_PHONEMES, lang_code="en-us")
    assert vc.engine == Engine.GLOWTTS
    assert vc.phoneme_type == PhonemeType.GRUUT
    assert vc.sample_rate == 22050
    assert vc.num_symbols == 7
    # "#" before the first word and after each word, and a break counts as a word
    assert vc.tokenizer.tokenize("ab, ˈb.") == [3, 5, 6, 3, 1, 3, 4, 6, 3, 2, 3]


def test_config_bridge_without_a_word_blank():
    with pytest.raises(KeyError, match="#"):
        voice_config_from_larynx({}, "0 _\n1 a\n", lang_code="en-us")


def test_config_bridge_native_roundtrip():
    vc = voice_config_from_larynx({"audio": {"sample_rate": 22050}, "model": {"num_symbols": 7}},
                                  LARYNX_PHONEMES, lang_code="en-us")
    native = vc.to_dict()
    assert native["engine"] == "glowtts"
    assert VoiceConfig.from_dict(dict(native)).engine == Engine.GLOWTTS


# --- coqui config bridge ---

_COQUI_CFG = {
    "use_phonemes": False, "add_blank": False, "enable_eos_bos_chars": False,
    "audio": {"sample_rate": 22050},
    "characters": {"pad": "_", "eos": "~", "bos": "^",
                   "characters": "abcçö", "punctuations": "!? ", "phonemes": ""},
}


def test_coqui_bridge_vocab_order():
    vc = voice_config_from_coqui(_COQUI_CFG, lang_code="tr")
    # [pad,eos,bos] + dedup(characters + punctuations)
    assert list(vc.tokenizer.vocabulary.char2idx)[:3] == ["_", "~", "^"]
    assert vc.tokenizer.vocabulary.char2idx["a"] == 3
    assert len(vc.tokenizer.vocabulary.char2idx) == 3 + 5 + 3   # specials + chars + punct
    assert vc.engine == Engine.GLOWTTS and vc.phoneme_type == PhonemeType.GRAPHEMES


def test_coqui_bridge_dedups_punctuation_in_characters():
    cfg = dict(_COQUI_CFG)
    cfg["characters"] = {**_COQUI_CFG["characters"], "characters": "abc!?", "punctuations": "!?"}
    vc = voice_config_from_coqui(cfg, lang_code="it")
    assert len(vc.tokenizer.vocabulary.char2idx) == 3 + 5  # punct already in characters, not double-counted


def test_coqui_bridge_phonemes_espeak():
    cfg = {**_COQUI_CFG, "use_phonemes": True}
    cfg["characters"] = {**_COQUI_CFG["characters"], "phonemes": "abɛ"}
    vc = voice_config_from_coqui(cfg, lang_code="en-us")
    assert vc.phoneme_type == PhonemeType.ESPEAK and vc.alphabet == Alphabet.IPA


# --- Griffin-Lim vocoder ---

def test_griffinlim_registered():
    assert "griffinlim" in list_vocoders()
    assert isinstance(build_vocoder(vocoder_type="griffinlim", config={"sample_rate": 22050}), GriffinLimVocoder)


def test_griffinlim_mel_to_audio():
    # GL synthesis needs librosa (phoonnx[train] extra, installed in CI)
    voc = GriffinLimVocoder(config={"sample_rate": 22050, "n_fft": 1024, "hop_length": 256,
                                    "num_mels": 80, "griffin_lim_iters": 4})
    audio = voc.mel_to_audio(np.zeros((1, 80, 20), np.float32))
    assert audio.ndim == 1 and audio.shape[0] > 0 and np.isfinite(audio).all()


def test_vocoder_stats_norm_preprocess():
    # config-flagged mel stats normalization (Coqui multiband-melgan style)
    voc = GriffinLimVocoder(config={"stats_norm": True, "mel_mean": [1.0, 2.0], "mel_std": [2.0, 4.0]})
    mel = np.array([[[3.0, 5.0], [6.0, 10.0]]], np.float32)  # [1, 2, T]
    out = voc._preprocess_mel(mel)
    # (mel - mean) / std  per channel
    assert np.allclose(out[0, 0], [(3 - 1) / 2, (5 - 1) / 2])
    assert np.allclose(out[0, 1], [(6 - 2) / 4, (10 - 2) / 4])


def test_vocoder_stats_norm_disabled_by_flag():
    voc = GriffinLimVocoder(config={"mel_mean": [1.0], "mel_std": [2.0]})  # no stats_norm flag
    mel = np.array([[[3.0, 5.0]]], np.float32)
    assert np.allclose(voc._preprocess_mel(mel), mel)  # untouched


def test_griffinlim_denormalize_symmetric():
    voc = GriffinLimVocoder(config={"max_norm": 4.0, "min_level_db": -100.0,
                                    "symmetric_norm": True, "signal_norm": True})
    # max_norm maps back to ~0 dB, -max_norm to min_level_db
    assert abs(float(voc._denormalize(np.array([4.0]))[0]) - 0.0) < 1e-6
    assert abs(float(voc._denormalize(np.array([-4.0]))[0]) - (-100.0)) < 1e-6
