"""A --phonemes-column of lists: one symbol for each element, " " as the word blank, and PhoneVITS word spans."""
import json
import multiprocessing
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import click.testing

from phoonnx.config import Alphabet, PhonemeType
from phoonnx.tokenizer import TTSTokenizer
from phoonnx_train import preprocess
from phoonnx_train.dataset_loaders import PreprocessorConfig, Utterance, jsonl_loader

TEXT = "tengo noventa y seis mil pesos para comprar los víveres."
# the phonemes of each word; a symbol with a combining mark is two elements
WORDS = [
    ["ˈ", "t", "e", "ŋ", "ɡ", "o"],
    ["n", "o", "ˈ", "β", "e", "n", "t", "a"],
    ["i"],
    ["ˈ", "s", "e", "i", "̯", "s"],
    ["ˈ", "m", "i", "l"],
    ["ˈ", "p", "e", "s", "o", "s"],
    ["ˈ", "p", "a", "ɾ", "a"],
    ["k", "o", "m", "p", "ɾ", "ˈ", "a", "ɾ"],
    ["l", "o", "s"],
    ["ˈ", "β", "i", "β", "e", "ɾ", "e", "s", "."],
]


def with_blanks(words):
    tokens = []
    for index, word in enumerate(words):
        tokens += ([" "] if index else []) + word
    return tokens


def config(tmp: str, **overrides) -> PreprocessorConfig:
    base = dict(
        input_dir=Path(tmp), output_dir=Path(tmp), language="es", sample_rate=16000,
        cache_dir=Path(tmp) / "cache", max_workers=1, single_speaker=False, speaker_id=None,
        phoneme_type=PhonemeType.ESPEAK, alphabet=Alphabet.IPA, phonemizer_model="",
        text_casing="ignore", dataset_name=None, audio_quality=None, skip_audio=True, debug=False,
        add_diacritics=False, phonemes_column="phon",
    )
    base.update(overrides)
    return PreprocessorConfig(**base)


class TestLoader(unittest.TestCase):
    def _load(self, *values):
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "d.jsonl"
            src.write_text("\n".join(json.dumps({"text": "hi", "audio": "a.wav", "phon": v}, ensure_ascii=False)
                                     for v in values), encoding="utf-8")
            return list(jsonl_loader(str(src), config(tmp)))

    def test_a_list_keeps_one_token_for_each_element_and_the_word_blanks(self):
        utt, = self._load(["h", "i", "̯", " ", "a"])
        self.assertEqual(utt.phonemes, ["h", "i", "̯", " ", "a"])
        self.assertTrue(utt.phonemes_precomputed)

    def test_a_precomposed_symbol_becomes_its_base_and_marks(self):
        utt, = self._load(["ã", " ", "õ", "d͡ʒ", "i", "\u032f", "t"])
        self.assertEqual(utt.phonemes, ["a", "\u0303", " ", "o", "\u0303", "d͡ʒ", "i", "\u032f", "t"])

    def test_an_empty_list_falls_back_to_the_phonemizer(self):
        utt, = self._load([])
        self.assertIsNone(utt.phonemes)
        self.assertFalse(utt.phonemes_precomputed)

    def test_a_string_still_splits_on_whitespace(self):
        utt, = self._load("h  i a")
        self.assertEqual(utt.phonemes, ["h", "i", "a"])


class TestWordSpans(unittest.TestCase):
    def test_the_spanish_example_has_ten_spans_aligned_to_its_ten_words(self):
        from phoonnx_train.phonevits.units import BOS, EOS, FIRST_GRAPHEME_ID, PUNCTUATION, WORD, phone_units
        tokens = with_blanks(WORDS)
        graphemes = {c: FIRST_GRAPHEME_ID + i for i, c in enumerate(sorted({c for c in TEXT if c not in " ."}))}
        utt = Utterance(TEXT, Path("a.wav"), phonemes=tokens, phonemes_precomputed=False, prepared_text=TEXT)
        units = phone_units(tokens, joined=True)
        segments = sorted({segment for _, segment in units if segment})
        segment_ids = {segment: i for i, segment in enumerate(segments)}

        fields = preprocess.phonevits_fields(utt, units, graphemes, segment_ids)

        spans = fields["word_spans"]
        self.assertEqual(len(spans), 10)
        text_ids, phone_ids = fields["text_ids"], fields["phone_ids"]
        self.assertEqual((phone_ids[0], phone_ids[-1]), (BOS, EOS))
        id_to_symbol = {i: c for c, i in {**graphemes, **PUNCTUATION}.items()}
        position = 1
        for span, word, phones in zip(spans, TEXT.split(), WORDS):
            start, end = span["text"]
            self.assertEqual("".join(id_to_symbol[i] for i in text_ids[start:end]), word)
            # one unit for each element, except the offglide mark that joins the vowel before it
            expected = len(phones) - phones.count("\u032f")
            self.assertEqual(span["phone"], [position, position + expected])
            position += expected + 1
            self.assertNotIn(WORD, phone_ids[span["phone"][0]:span["phone"][1]])
        self.assertEqual(position, len(phone_ids))
        self.assertIn("i\u032f", segments)


class TestPreprocessEndToEnd(unittest.TestCase):
    def test_list_phonemes_give_spans_and_the_language_count_follows_the_map(self):
        rows = [{"text": "olá mundo", "audio": "a.wav", "lang": "pt-PT",
                 "phon": ["o", "l", "á", " ", "m", "u", "n", "d", "o"]},
                {"text": "sim senhor", "audio": "b.wav", "lang": "pt-PT",
                 "phon": ["s", "i", "m", " ", "s", "e", "n", "o", "r"]}]
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "metadata.jsonl"
            src.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
            symbols = ["_", "^", "$", " ", "o", "l", "a", "\u0301", "m", "u", "n", "d", "s", "i", "e", "r"]
            (tmp / "prev.json").write_text(json.dumps({"phoneme_id_map": {s: [i] for i, s in enumerate(symbols)},
                                                       "num_symbols": len(symbols)}), encoding="utf-8")
            args = ["-i", str(src), "-o", str(tmp / "out"), "-l", "pt-PT", "--phoneme-type", "graphemes",
                    "--alphabet", "unicode", "--skip-audio", "--max-workers", "1", "--phonevits",
                    "--phonemes-column", "phon", "--lang-column", "lang", "--prev-config", str(tmp / "prev.json"),
                    "--lang-id-map", "pt-PT=0,es=14,ca=15"]
            with patch.object(preprocess.workers, "Process", multiprocessing.get_context("fork").Process):
                result = click.testing.CliRunner().invoke(preprocess.cli, args)
            self.assertEqual(result.exit_code, 0, result.output)
            out = [json.loads(line) for line in (tmp / "out" / "dataset.jsonl").read_text(encoding="utf-8").splitlines()]
            cfg = json.loads((tmp / "out" / "config.json").read_text(encoding="utf-8"))
        # two languages have no rows; the count still is the highest id plus one
        self.assertEqual(cfg["num_langs"], 16)
        self.assertEqual([r["language_id"] for r in out], [0, 0])
        self.assertTrue(all(r["word_spans"] is not None and len(r["word_spans"]) == 2 for r in out))
        self.assertIn("2 mixable, 0 not mixable", result.output)


class TestCorpusOnlyMap(unittest.TestCase):
    def test_the_map_of_precomputed_phonemes_holds_their_symbols(self):
        rows = [{"text": "olá mundo", "audio": "a.wav", "phon": ["o", "l", "ã", " ", "m", "u"]}]
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "metadata.jsonl"
            src.write_text(json.dumps(rows[0], ensure_ascii=False) + "\n", encoding="utf-8")
            args = ["-i", str(src), "-o", str(tmp / "out"), "-l", "pt-PT", "--phoneme-type", "graphemes",
                    "--alphabet", "unicode", "--skip-audio", "--max-workers", "1", "--corpus-only-map",
                    "--phonevits", "--phonemes-column", "phon"]
            with patch.object(preprocess.workers, "Process", multiprocessing.get_context("fork").Process):
                result = click.testing.CliRunner().invoke(preprocess.cli, args)
            self.assertEqual(result.exit_code, 0, result.output)
            config_out = json.loads((tmp / "out" / "config.json").read_text(encoding="utf-8"))
        self.assertNotIn("phoneme_id_map", config_out)
        # phonematcher keeps the nasal vowel as one segment
        self.assertEqual(config_out["ctc_segments"], ["l", "m", "o", "u", "\u00e3"])


class TestNumLangs(unittest.TestCase):
    def _run(self, *extra):
        row = {"text": "olá mundo", "audio": "a.wav", "phon": ["o", "l", "á", " ", "m", "u", "n", "d", "o"]}
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "metadata.jsonl"
            src.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
            args = ["-i", str(src), "-o", str(tmp / "out"), "-l", "pt-PT", "--phoneme-type", "graphemes",
                    "--alphabet", "unicode", "--skip-audio", "--max-workers", "1", "--phonemes-column", "phon",
                    "--lang-id-map", "pt-PT=0,es=1", "--prev-config", str(tmp / "prev.json"), *extra]
            symbols = ["_", "^", "$", " ", "o", "l", "a", "\u0301", "m", "u", "n", "d"]
            (tmp / "prev.json").write_text(json.dumps({"phoneme_id_map": {s: [i] for i, s in enumerate(symbols)},
                                                       "num_symbols": len(symbols)}), encoding="utf-8")
            with patch.object(preprocess.workers, "Process", multiprocessing.get_context("fork").Process):
                result = click.testing.CliRunner().invoke(preprocess.cli, args)
            cfg = None
            if result.exit_code == 0:
                cfg = json.loads((tmp / "out" / "config.json").read_text(encoding="utf-8"))
        return result, cfg

    def test_num_langs_sets_the_language_count_of_the_config(self):
        result, cfg = self._run("--num-langs", "16")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual((cfg["num_langs"], cfg["lang_id_map"]), (16, {"pt-PT": 0, "es": 1}))

    def test_without_num_langs_the_count_is_the_highest_id_plus_one(self):
        result, cfg = self._run()
        self.assertEqual(cfg["num_langs"], 2)

    def test_num_langs_below_the_map_stops_the_run(self):
        result, _ = self._run("--num-langs", "1")
        self.assertEqual(result.exit_code, 2)
        self.assertIn("--num-langs 1 is below the highest id", result.output)


class TestCheckpointLangs(unittest.TestCase):
    def test_the_checkpoint_count_wins_only_when_it_is_larger(self):
        import torch
        from phoonnx_train.train import _checkpoint_langs

        with TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "c.ckpt"
            torch.save({"state_dict": {}, "hyper_parameters": {"n_langs": 16}}, ckpt)
            self.assertEqual(_checkpoint_langs(str(ckpt), 14), 16)
            self.assertIsNone(_checkpoint_langs(str(ckpt), 16))
            self.assertIsNone(_checkpoint_langs(str(ckpt), 18))
            self.assertIsNone(_checkpoint_langs(str(Path(tmp) / "missing.ckpt"), 14))


if __name__ == "__main__":
    unittest.main()
