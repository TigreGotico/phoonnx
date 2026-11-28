"""PhoneVITS preprocessing: text ids, phone ids and word spans (--phonevits).

The fixture uses the ``graphemes`` phonemizer with the ``unicode`` alphabet:
it needs no download, and it gives one phone symbol per letter, so the
expected phones of a word are its letters.
"""
import json
import multiprocessing
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import click.testing

from phoonnx_train import preprocess

ROWS = [
    {"text": "olá mundo", "audio": "a.wav"},
    {"text": "O gato dorme.", "audio": "b.wav"},
    # "-" is a word in the text, but the phonemizer drops it: the counts differ
    {"text": "sim - não", "audio": "c.wav"},
]

# config.json fields that name the installed versions or the temp dir, not the corpus
VOLATILE_CONFIG_KEYS = {"dataset", "phoonnx_version", "phonemizer_registry_version", "phonemizer_identity"}

# The output of origin/dev (before --phonevits) for ROWS, with the temp dir as TMP.
DEV_JSONL = (
    '{"text": "olá mundo", "audio_path": "a.wav", "speaker": null, "speaker_id": null, "phonemes": ["o", "l", "á", " ", "m", "u", "n", "d", "o"], "phoneme_ids": [1, 0, 13, 0, 10, 0, 18, 0, 3, 0, 11, 0, 17, 0, 12, 0, 6, 0, 13, 0, 2], "audio_norm_path": null, "audio_spec_path": null, "d_vector_path": null, "language_id": null, "f0_path": null, "row_id": "a.wav", "extras": {}}\n'
    '{"text": "O gato dorme.", "audio_path": "b.wav", "speaker": null, "speaker_id": null, "phonemes": ["o", " ", "g", "a", "t", "o", " ", "d", "o", "r", "m", "e", "."], "phoneme_ids": [1, 0, 13, 0, 3, 0, 8, 0, 5, 0, 16, 0, 13, 0, 3, 0, 6, 0, 13, 0, 14, 0, 11, 0, 7, 0, 4, 0, 2], "audio_norm_path": null, "audio_spec_path": null, "d_vector_path": null, "language_id": null, "f0_path": null, "row_id": "b.wav", "extras": {}}\n'
    '{"text": "sim - não", "audio_path": "c.wav", "speaker": null, "speaker_id": null, "phonemes": ["s", "i", "m", " ", "n", "ã", "o"], "phoneme_ids": [1, 0, 15, 0, 9, 0, 11, 0, 3, 0, 12, 0, 19, 0, 13, 0, 2], "audio_norm_path": null, "audio_spec_path": null, "d_vector_path": null, "language_id": null, "f0_path": null, "row_id": "c.wav", "extras": {}}\n'
)
DEV_CONFIG = {
    "audio": {
        "sample_rate": 22050,
        "quality": "out"
    },
    "lang_code": "pt-PT",
    "inference": {
        "noise_scale": 0.667,
        "length_scale": 1,
        "noise_w": 0.8,
        "add_diacritics": False
    },
    "alphabet": "unicode",
    "phoneme_type": "graphemes",
    "phonemizer_model": "",
    "keep_punctuation": True,
    "text_casing": "ignore",
    "phoneme_id_map": {
        "_": 0,
        "^": 1,
        "$": 2,
        " ": 3,
        ".": 4,
        "a": 5,
        "d": 6,
        "e": 7,
        "g": 8,
        "i": 9,
        "l": 10,
        "m": 11,
        "n": 12,
        "o": 13,
        "r": 14,
        "s": 15,
        "t": 16,
        "u": 17,
        "á": 18,
        "ã": 19
    },
    "num_symbols": 20,
    "num_speakers": 1,
    "speaker_id_map": {},
    "phonemizer_registry": "scriptconv",
    "phonemes_phonemized": 3,
    "phonemes_from_column": 0
}


def _run(tmp: Path, *extra: str) -> click.testing.Result:
    src = tmp / "metadata.jsonl"
    with open(src, "w", encoding="utf-8") as f:
        for row in ROWS:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    args = ["-i", str(src), "-o", str(tmp / "out"), "-l", "pt-PT",
            "--phoneme-type", "graphemes", "--alphabet", "unicode",
            "--skip-audio", "--max-workers", "1", *extra]
    # fork: the worker skips the re-import that the 3.14 forkserver default does
    with patch.object(preprocess, "Process", multiprocessing.get_context("fork").Process):
        return click.testing.CliRunner().invoke(preprocess.cli, args)


def _outputs(tmp: Path):
    rows = [json.loads(line) for line in (tmp / "out" / "dataset.jsonl").read_text(encoding="utf-8").splitlines()]
    config = json.loads((tmp / "out" / "config.json").read_text(encoding="utf-8"))
    return rows, config


class TestPhoneVitsPreprocess(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = TemporaryDirectory()
        tmp = Path(cls._tmp.name)
        cls.result = _run(tmp, "--phonevits")
        assert cls.result.exit_code == 0, cls.result.output
        cls.rows, cls.config = _outputs(tmp)
        cls.by_text = {row["text"]: row for row in cls.rows}
        cls.id_to_phone = {i: s for s, i in cls.config["phoneme_id_map"].items()}
        cls.id_to_grapheme = {i: s for s, i in cls.config["grapheme_id_map"].items()}

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_config_names_the_engine_and_keeps_the_phonemizer(self):
        self.assertEqual((self.config["engine"], self.config["phoneme_type"]), ("phonevits", "graphemes"))

    def test_config_loads(self):
        from phoonnx.config import Engine, PhonemeType, VoiceConfig
        config = VoiceConfig.from_dict(self.config)
        self.assertEqual((config.engine, config.phoneme_type), (Engine.PHONEVITS, PhonemeType.GRAPHEMES))

    def test_grapheme_ids_follow_the_last_phone_id(self):
        phone_ids = set(self.config["phoneme_id_map"].values())
        grapheme_ids = set(self.config["grapheme_id_map"].values())
        self.assertFalse(phone_ids & grapheme_ids)
        self.assertEqual(min(grapheme_ids), max(phone_ids) + 1)
        self.assertEqual(sorted(phone_ids | grapheme_ids), list(range(self.config["num_symbols"])))

    def test_special_ids_are_shared(self):
        phone_map = self.config["phoneme_id_map"]
        self.assertEqual([phone_map[s] for s in "_^$ "], [0, 1, 2, 3])
        self.assertNotIn(" ", self.config["grapheme_id_map"])

    def test_symbol_kinds(self):
        kinds = self.config["symbol_kinds"]
        self.assertEqual(len(kinds), self.config["num_symbols"])
        for i in self.config["phoneme_id_map"].values():
            self.assertEqual(kinds[str(i)], "phone")
        for i in self.config["grapheme_id_map"].values():
            self.assertEqual(kinds[str(i)], "grapheme")

    def test_text_ids_spell_the_normalised_text(self):
        row = self.by_text["olá mundo"]
        ids = row["text_ids"]
        self.assertEqual(ids[0], 1)
        self.assertEqual(ids[-1], 2)
        spelled = "".join(" " if i == 3 else self.id_to_grapheme[i] for i in ids[1:-1])
        self.assertEqual(spelled, "olá mundo")

    def test_phone_ids_are_the_phoneme_ids(self):
        for row in self.rows:
            self.assertEqual(row["phone_ids"], row["phoneme_ids"])

    def test_word_spans_slice_back_to_each_word(self):
        row = self.by_text["olá mundo"]
        spans = row["word_spans"]
        words = []
        for span in spans:
            ts, te = span["text"]
            ps, pe = span["phone"]
            text = "".join(self.id_to_grapheme[i] for i in row["text_ids"][ts:te])
            span_ids = row["phone_ids"][ps:pe]
            # the span starts and ends on a symbol; the tokenizer's blanks (id 0) sit between them
            self.assertNotIn(0, (span_ids[0], span_ids[-1]))
            phones = [self.id_to_phone[i] for i in span_ids if i != 0]
            words.append((text, phones))
        self.assertEqual(words, [("olá", ["o", "l", "á"]), ("mundo", ["m", "u", "n", "d", "o"])])

    def test_word_spans_keep_word_order_and_punctuation_in_text(self):
        row = self.by_text["O gato dorme."]
        texts = ["".join(self.id_to_grapheme[i] for i in row["text_ids"][s["text"][0]:s["text"][1]])
                 for s in row["word_spans"]]
        phones = ["".join(self.id_to_phone[i] for i in row["phone_ids"][s["phone"][0]:s["phone"][1]] if i != 0)
                  for s in row["word_spans"]]
        self.assertEqual(texts, ["O", "gato", "dorme."])
        self.assertEqual(phones, ["o", "gato", "dorme."])

    def test_word_count_mismatch_gives_null_spans(self):
        row = self.by_text["sim - não"]
        self.assertIsNone(row["word_spans"])
        self.assertTrue(row["text_ids"])
        self.assertTrue(row["phone_ids"])

    def test_report_counts(self):
        self.assertIn("PhoneVITS: 3 utterances in, 3 out, 2 mixable, 1 not mixable", self.result.output)


class TestNfc(unittest.TestCase):
    def test_nfc_and_nfd_give_the_same_text_ids(self):
        nfc, nfd = "caf\u00e9", "cafe\u0301"
        text_ids = []
        for text in (nfc, nfd):
            with TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                src = tmp / "metadata.jsonl"
                src.write_text(json.dumps({"text": text, "audio": "a.wav"}, ensure_ascii=False) + "\n",
                               encoding="utf-8")
                args = ["-i", str(src), "-o", str(tmp / "out"), "-l", "pt-PT",
                        "--phoneme-type", "graphemes", "--alphabet", "unicode",
                        "--skip-audio", "--max-workers", "1", "--phonevits"]
                with patch.object(preprocess, "Process", multiprocessing.get_context("fork").Process):
                    result = click.testing.CliRunner().invoke(preprocess.cli, args)
                self.assertEqual(result.exit_code, 0, result.output)
                rows, config = _outputs(tmp)
            id_to_grapheme = {i: c for c, i in config["grapheme_id_map"].items()}
            text_ids.append("".join(id_to_grapheme.get(i, "|") for i in rows[0]["text_ids"]))
        # BOS and EOS are not graphemes; the four letters between them are the NFC form
        self.assertEqual(text_ids, ["|caf\u00e9|", "|caf\u00e9|"])


class TestPhoneVitsInference(unittest.TestCase):
    def test_a_phonevits_voice_is_not_synthesised_as_vits(self):
        from phoonnx.engines import detect_engine
        with self.assertRaisesRegex(ValueError, "'phonevits' engine has no inference adapter"):
            detect_engine(config={"engine": "phonevits", "phoneme_type": "graphemes"})


class TestWithoutPhoneVits(unittest.TestCase):
    def test_output_equals_dev(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            result = _run(tmp)
            self.assertEqual(result.exit_code, 0, result.output)
            jsonl = (tmp / "out" / "dataset.jsonl").read_text(encoding="utf-8").replace(str(tmp), "TMP")
            config = json.loads((tmp / "out" / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(jsonl, DEV_JSONL)
        stable = {k: v for k, v in config.items() if k not in VOLATILE_CONFIG_KEYS}
        self.assertEqual(stable, DEV_CONFIG)


class TestDatasetFields(unittest.TestCase):
    def _utterances(self, tmp: Path, phonevits: bool):
        import torch
        from phoonnx_train.vits.dataset import PhoonnxDataset
        torch.save(torch.zeros(1, 8192), tmp / "a.pt")
        torch.save(torch.zeros(4, 20), tmp / "s.pt")
        lines = []
        for text_ids, spans in (([1, 30, 31, 2], [{"text": [1, 3], "phone": [1, 4]}]), ([1, 30, 2], None)):
            row = {"phoneme_ids": [1, 5, 0, 6, 2][:len(text_ids) + 1],
                   "audio_norm_path": str(tmp / "a.pt"), "audio_spec_path": str(tmp / "s.pt")}
            if phonevits:
                row.update(text_ids=text_ids, phone_ids=row["phoneme_ids"], word_spans=spans)
            lines.append(json.dumps(row))
        (tmp / "d.jsonl").write_text("\n".join(lines), encoding="utf-8")
        return PhoonnxDataset([tmp / "d.jsonl"])

    def test_collate_pads_the_phonevits_fields(self):
        from phoonnx_train.vits.dataset import UtteranceCollate
        with TemporaryDirectory() as tmp:
            dataset = self._utterances(Path(tmp), phonevits=True)
            batch = UtteranceCollate(False, 8192)([dataset[0], dataset[1]])
        self.assertEqual(batch.text_ids.tolist(), [[1, 30, 31, 2], [1, 30, 2, 0]])
        self.assertEqual(batch.text_lengths.tolist(), [4, 3])
        self.assertEqual(batch.phone_ids.tolist(), [[1, 5, 0, 6, 2], [1, 5, 0, 6, 0]])
        self.assertEqual(batch.phone_lengths.tolist(), [5, 4])
        self.assertEqual(batch.word_spans, [[{"text": [1, 3], "phone": [1, 4]}], None])

    def test_rows_without_the_fields_give_none(self):
        from phoonnx_train.vits.dataset import UtteranceCollate
        with TemporaryDirectory() as tmp:
            dataset = self._utterances(Path(tmp), phonevits=False)
            batch = UtteranceCollate(False, 8192)([dataset[0], dataset[1]])
        self.assertEqual((batch.text_ids, batch.phone_ids, batch.word_spans), (None, None, None))
        self.assertEqual(batch.phoneme_ids.tolist(), [[1, 5, 0, 6, 2], [1, 5, 0, 6, 0]])

    def test_a_batch_with_some_phonevits_rows_raises(self):
        from phoonnx_train.vits.dataset import UtteranceCollate
        with TemporaryDirectory() as tmp:
            with_fields = self._utterances(Path(tmp), phonevits=True)[0]
            without = self._utterances(Path(tmp), phonevits=False)[1]
            with self.assertRaisesRegex(ValueError, "1 of 2 rows in the batch have no PhoneVITS fields"):
                UtteranceCollate(False, 8192)([with_fields, without])
