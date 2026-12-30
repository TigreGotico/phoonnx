"""A --lang-column row is normalised and phonemized in its own language, and gets its own language id."""
import queue
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import scriptconv.frontend as scriptconv_frontend
from scriptconv.phonemizers.base import GraphemePhonemizer

from phoonnx.config import Alphabet, PhonemeType, voice_frontend
from phoonnx_train import preprocess
from phoonnx_train.dataset_loaders import PreprocessorConfig, Utterance


class _Detector:
    def reset(self):
        pass

    def __call__(self, audio_array, sample_rate=16000):
        return 1.0


def _config(tmp: Path, **overrides) -> PreprocessorConfig:
    base = dict(
        input_dir=tmp, output_dir=tmp, language="ar", sample_rate=16000, cache_dir=tmp / "cache",
        max_workers=1, single_speaker=False, speaker_id=None, phoneme_type=PhonemeType.ESPEAK,
        alphabet=Alphabet.IPA, phonemizer_model="", text_casing="ignore", dataset_name=None,
        audio_quality=None, skip_audio=True, debug=False, add_diacritics=True, lang_column="lang",
    )
    base.update(overrides)
    return PreprocessorConfig(**base)


class TestRowLanguage(unittest.TestCase):
    def _run(self, config, utterances, built):
        def make_frontend(language=None):
            built.append(language)
            return voice_frontend(GraphemePhonemizer(), language or config.language)

        task_q, result_q = queue.Queue(), queue.Queue()
        task_q.put(list(utterances))
        task_q.put(None)
        # the diacritizer marks the language it runs in
        with patch.object(preprocess.workers, "make_silence_detector", return_value=_Detector()), \
                patch.object(scriptconv_frontend, "diacritize", side_effect=lambda text, lang, **_: f"D{lang}{text}"):
            preprocess.phonemize_worker(config, task_q, result_q, make_frontend)
        return [result_q.get()[0] for _ in utterances]

    def test_each_row_runs_the_frontend_of_its_language(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            path = tmp / "a.wav"
            rows = [Utterance("hi", path, extras={"lang": "fa"}), Utterance("hi", path),
                    Utterance("hi", path, extras={"lang": "ar"}), Utterance("hi", path, extras={"lang": "fa"})]
            built = []
            done = self._run(_config(tmp), rows, built)
        self.assertEqual(["".join(u.phonemes) for u in done], ["dfahi", "darhi", "darhi", "dfahi"])
        self.assertEqual(built, ["fa", None], "one frontend for each language")

    def test_without_a_lang_column_every_row_uses_the_default_language(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            built = []
            rows = [Utterance("hi", tmp / "a.wav", extras={"lang": "fa"})]
            done = self._run(_config(tmp, lang_column=None), rows, built)
        self.assertEqual("".join(done[0].phonemes), "darhi")
        self.assertEqual(built, [None])

    def test_precomputed_rows_build_no_phonemizer_of_their_language(self):
        """espeak has no voice for gl or ast: a row with its own phonemes still gets its text prepared."""
        from functools import partial

        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            config = _config(tmp, add_diacritics=False, phonevits=True, language="es")
            rows = [Utterance("Tengo 21 casas", tmp / "a.wav", phonemes=list("tengo"), phonemes_precomputed=True,
                              extras={"lang": lang}) for lang in ("gl", "ast")]
            task_q, result_q = queue.Queue(), queue.Queue()
            task_q.put(rows)
            task_q.put(None)
            make = partial(preprocess.build_row_frontend, PhonemeType.ESPEAK, Alphabet.IPA, "", True, False, "es")
            with patch.object(preprocess.workers, "make_silence_detector", return_value=_Detector()):
                preprocess.phonemize_worker(config, task_q, result_q, make)
            done = [result_q.get()[0] for _ in rows]
        self.assertEqual([u.prepared_text for u in done], ["Tengo vinte e unha casas", "Tengo ventiún casas"])

    def test_row_language_is_none_for_the_default_language(self):
        config = _config(Path("."))
        self.assertIsNone(preprocess.row_language(Utterance("x", Path("a"), extras={"lang": "ar"}), config))
        self.assertEqual(preprocess.row_language(Utterance("x", Path("a"), extras={"lang": "fa"}), config), "fa")

    def test_the_row_frontend_builder_takes_the_row_language(self):
        with patch.object(preprocess.identity, "build_frontend", return_value="built") as build:
            preprocess.build_row_frontend(PhonemeType.ESPEAK, Alphabet.IPA, "", True, False, "pt", "ca")
            preprocess.build_row_frontend(PhonemeType.ESPEAK, Alphabet.IPA, "", True, False, "pt")
        self.assertEqual([c.args[4] for c in build.call_args_list], ["ca", "pt"])


if __name__ == "__main__":
    unittest.main()
