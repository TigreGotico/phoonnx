"""A ``seed`` in the call parameters fixes the noise of SuperTonic."""
import numpy as np

from phoonnx.engines.base import AdapterSynthesisRequest
from phoonnx.engines.supertonic import SuperTonicAdapter
from tests.engines.test_supertonic import _FakeSession


def _adapter():
    ad = SuperTonicAdapter(total_step=2)
    ad.duration_predictor = _FakeSession(outputs=lambda feed: [np.array([1.0], np.float32)])
    ad.text_encoder = _FakeSession(
        outputs=lambda feed: [np.zeros((1, 256, feed["text_ids"].shape[1]), np.float32)])
    # The audio is the latent, so the noise reaches the samples.
    ad.vocoder = _FakeSession(outputs=lambda feed: [feed["latent"].reshape(1, -1)])
    ad.style_ttl = np.zeros((1, 50, 256), np.float32)
    ad.style_dp = np.zeros((1, 8, 16), np.float32)
    ad.sample_rate = 44100
    ad.base_chunk_size = 512
    ad.chunk_compress_factor = 6
    ad.latent_dim = 24
    return ad


def _say(ad, ids=(1, 2, 3), **params):
    estimator = _FakeSession(outputs=lambda feed: [feed["noisy_latent"]])
    request = AdapterSynthesisRequest(
        phoneme_ids=np.array([ids], np.int64), phoneme_lengths=np.array([len(ids)], np.int64),
        speaker_id=0, language_id=0, params=params)
    audio = ad.synthesize(request, estimator).audio
    return audio, estimator


def test_the_same_seed_gives_the_same_audio():
    ad = _adapter()
    first, _ = _say(ad, seed=0)
    second, _ = _say(ad, seed=0)
    assert first.size > 0
    assert np.array_equal(first, second)


def test_another_seed_gives_other_audio():
    ad = _adapter()
    assert not np.array_equal(_say(ad, seed=0)[0], _say(ad, seed=1)[0])


def test_no_seed_gives_other_audio_each_time():
    ad = _adapter()
    assert not np.array_equal(_say(ad)[0], _say(ad)[0])


def test_the_chunks_of_one_seeded_text_get_other_noise():
    # The voice makes one request per chunk with the same params.
    ad = _adapter()
    ids_one, ids_two = (1, 2, 3, 4), (5, 6, 7, 8)
    _, first = _say(ad, ids_one, seed=0)
    _, second = _say(ad, ids_two, seed=0)
    # The step is the identity, so the feed of a step is the noise of the chunk.
    noise_one, noise_two = (e.last_feed["noisy_latent"] for e in (first, second))
    assert noise_one.shape == noise_two.shape
    assert not np.array_equal(noise_one, noise_two)
    assert not np.array_equal(noise_one[..., :10], noise_two[..., :10])
