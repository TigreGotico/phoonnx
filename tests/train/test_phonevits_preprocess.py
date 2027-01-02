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
import pytest

from phoonnx_train import preprocess
from phoonnx_train.preprocess.phonevits_rows import phonevits_symbols

ROWS = [
    {"text": "ol\u00e1 mundo", "audio": "a.wav"},
    {"text": "O gato dorme.", "audio": "b.wav"},
    # "-" is a word in the text, but the phonemizer drops it: the counts differ
    {"text": "sim - n\u00e3o", "audio": "c.wav"},
]

# config.json fields that name the installed versions or the temp dir, not the corpus
VOLATILE_CONFIG_KEYS = {"dataset", "phoonnx_version", "phonemizer_registry_version", "phonemizer_identity"}

# The output without --phonevits for ROWS, with the temp dir as TMP.
DEV_JSONL = (
    '{"text": "ol\u00e1 mundo", "audio_path": "a.wav", "speaker": null, "speaker_id": null, "phonemes": ["o", "l", "\u00e1", " ", "m", "u", "n", "d", "o"], "phoneme_ids": [1, 0, 13, 0, 10, 0, 18, 0, 3, 0, 11, 0, 17, 0, 12, 0, 6, 0, 13, 0, 2], "audio_norm_path": null, "audio_spec_path": null, "d_vector_path": null, "language_id": null, "f0_path": null, "row_id": "a.wav", "extras": {}}\n'
    '{"text": "O gato dorme.", "audio_path": "b.wav", "speaker": null, "speaker_id": null, "phonemes": ["o", " ", "g", "a", "t", "o", " ", "d", "o", "r", "m", "e", "."], "phoneme_ids": [1, 0, 13, 0, 3, 0, 8, 0, 5, 0, 16, 0, 13, 0, 3, 0, 6, 0, 13, 0, 14, 0, 11, 0, 7, 0, 4, 0, 2], "audio_norm_path": null, "audio_spec_path": null, "d_vector_path": null, "language_id": null, "f0_path": null, "row_id": "b.wav", "extras": {}}\n'
    '{"text": "sim - n\u00e3o", "audio_path": "c.wav", "speaker": null, "speaker_id": null, "phonemes": ["s", "i", "m", " ", "n", "\u00e3", "o"], "phoneme_ids": [1, 0, 15, 0, 9, 0, 11, 0, 3, 0, 12, 0, 19, 0, 13, 0, 2], "audio_norm_path": null, "audio_spec_path": null, "d_vector_path": null, "language_id": null, "f0_path": null, "row_id": "c.wav", "extras": {}}\n'
)
DEV_CONFIG = {
    # the symbols of the "phonemes" of DEV_JSONL, counted by hand
    "phoneme_counts": {" ": 4, ".": 1, "a": 1, "d": 2, "e": 1, "g": 1, "i": 1, "l": 1, "m": 3, "n": 2, "o": 6,
                       "r": 1, "s": 1, "t": 1, "u": 1, "\u00e1": 1, "\u00e3": 1},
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
        "\u00e1": 18,
        "\u00e3": 19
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
    # fork: the worker skips the imports that a spawned worker repeats
    with patch.object(preprocess.workers, "Process", multiprocessing.get_context("fork").Process):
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

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_config_names_the_engine_and_keeps_the_phonemizer(self):
        self.assertEqual((self.config["engine"], self.config["phoneme_type"]), ("phonevits", "graphemes"))

    def test_config_loads(self):
        from phoonnx.config import Engine, PhonemeType, VoiceConfig
        config = VoiceConfig.from_dict(self.config)
        self.assertEqual((config.engine, config.phoneme_type), (Engine.PHONEVITS, PhonemeType.GRAPHEMES))

    def test_the_config_has_no_phone_id_map(self):
        self.assertNotIn("phoneme_id_map", self.config)
        self.assertNotIn("symbol_kinds", self.config)

    def test_special_ids(self):
        self.assertEqual(self.config["special_ids"],
                         {"_": 0, "^": 1, "$": 2, " ": 3, "<phone>": 4, "\u02c8": 5, "\u02cc": 6,
                          ",": 7, ".": 8, "!": 9, "?": 10, ":": 11, ";": 12})

    def test_grapheme_ids_start_at_13_in_sorted_order(self):
        # the characters of the three texts without a blank and the full stop, in code point order
        chars = ["-", "O", "a", "d", "e", "g", "i", "l", "m", "n", "o", "r", "s", "t", "u", "\u00e1", "\u00e3"]
        self.assertEqual(self.config["grapheme_id_map"], {c: 13 + i for i, c in enumerate(chars)})
        self.assertEqual(self.config["num_symbols"], 13 + len(chars))

    def test_the_inventory_lists_the_segments_of_all_rows(self):
        # phonematcher reads an acute accent as a high tone (a + U+02E6) and g as U+0261
        self.assertEqual(self.config["ctc_segments"],
                         ["a", "a\u02e6", "d", "e", "i", "l", "m", "n", "o", "r", "s", "t", "u", "\u00e3", "\u0261"])

    def test_features_are_read_by_name(self):
        names = self.config["feature_names"]
        self.assertEqual(len(names), len(self.config["segment_features"][0]))
        for segment, vector in zip(self.config["ctc_segments"], self.config["segment_features"]):
            values = dict(zip(names, vector))
            if segment == "a":
                # the vowel a: syllabic, sonorant, not consonantal, voiced, low, no tone
                self.assertEqual([values[n] for n in ("syl", "son", "cons", "voi", "lo", "tone_is")],
                                 [1, 1, -1, 1, 1, 0])
            if segment == "s":
                self.assertEqual([values[n] for n in ("syl", "cons", "strid", "voi")], [-1, 1, 1, -1])

    def test_text_ids_spell_the_normalised_text(self):
        row = self.by_text["ol\u00e1 mundo"]
        ids = row["text_ids"]
        self.assertEqual((ids[0], ids[-1]), (1, 2))
        by_id = {i: c for c, i in self.config["grapheme_id_map"].items()}
        self.assertEqual("".join(" " if i == 3 else by_id[i] for i in ids[1:-1]), "ol\u00e1 mundo")

    def test_phone_ids_and_segment_index(self):
        row = self.by_text["ol\u00e1 mundo"]
        inventory = self.config["ctc_segments"]
        self.assertEqual(row["phone_ids"], [1, 4, 4, 4, 3, 4, 4, 4, 4, 4, 2])
        self.assertEqual(row["segment_index"],
                         [-1] + [inventory.index(c) for c in ("o", "l", "a\u02e6")] + [-1] + [inventory.index(c) for c in "mundo"]
                         + [-1])
        self.assertEqual(row["phoneme_ids"], row["phone_ids"])

    def test_punctuation_is_a_special_unit(self):
        row = self.by_text["O gato dorme."]
        self.assertEqual(row["phone_ids"], [1, 4, 3, 4, 4, 4, 4, 3, 4, 4, 4, 4, 4, 8, 2])
        self.assertEqual(row["segment_index"][-2], -1)

    def test_word_spans_slice_back_to_each_word(self):
        row = self.by_text["O gato dorme."]
        self.assertEqual(row["word_spans"], [{"text": [1, 2], "phone": [1, 2]},
                                              {"text": [3, 7], "phone": [3, 7]},
                                              {"text": [8, 14], "phone": [8, 14]}])
        self.assertEqual(self.by_text["ol\u00e1 mundo"]["word_spans"],
                         [{"text": [1, 4], "phone": [1, 4]}, {"text": [5, 10], "phone": [5, 10]}])

    def test_word_count_mismatch_gives_null_spans(self):
        row = self.by_text["sim - n\u00e3o"]
        self.assertIsNone(row["word_spans"])
        self.assertTrue(row["text_ids"])
        self.assertTrue(row["phone_ids"])

    def test_the_rows_have_no_teacher_ids_without_a_teacher(self):
        self.assertTrue(all("teacher_ids" not in row for row in self.rows))

    def test_report_counts(self):
        self.assertIn("PhoneVITS: 3 utterances in, 3 out, 2 mixable, 1 not mixable", self.result.output)


def test_text_punctuation_takes_its_special_id():
    row = preprocess.Utterance("a, b.", Path("a.wav"), phonemes=["a"], prepared_text="a, b.")
    graphemes, segments = phonevits_symbols({"phoneme_id_map": {}}, [row], {id(row): [(4, "a")]})
    assert set(graphemes) == {"a", "b"}
    # BOS, a, the comma (7), the word blank, b, the full stop (8), EOS
    assert preprocess.phonevits_fields(row, [(4, "a")], graphemes, segments)["text_ids"] == [1, 13, 7, 3, 14, 8, 2]


@pytest.mark.parametrize("mark, special_id", [(",", 7), (".", 8), ("!", 9), ("?", 10), (":", 11), (";", 12)])
def test_a_mark_has_one_id_in_the_text_and_in_the_phones(tmp_path, mark, special_id):
    row = {"text": f"a{mark}", "audio": "a.wav", "phones": ["a", mark]}
    src = tmp_path / "metadata.jsonl"
    src.write_text(json.dumps(row) + "\n", encoding="utf-8")
    args = ["-i", str(src), "-o", str(tmp_path / "out"), "-l", "pt-PT", "--phoneme-type", "graphemes",
            "--alphabet", "unicode", "--skip-audio", "--max-workers", "1", "--phonevits", "--phonemes-column", "phones"]
    with patch.object(preprocess.workers, "Process", multiprocessing.get_context("fork").Process):
        result = click.testing.CliRunner().invoke(preprocess.cli, args)
    if result.exit_code:
        raise RuntimeError(result.output)
    (written,), config = _outputs(tmp_path)
    # BOS, the letter, the mark, EOS
    assert (written["text_ids"], written["phone_ids"]) == ([1, 13, special_id, 2], [1, 4, special_id, 2])
    assert config["grapheme_id_map"] == {"a": 13}
    assert config["num_symbols"] == 14


class TestPhoneColumn(unittest.TestCase):
    """A list column with stress marks, punctuation and a precomposed segment."""

    ROW = {"text": "ol\u00e1 mundo,", "audio": "a.wav", "phoneme_ids": [1, 0, 9, 2],
           "phones": ["\u02c8o", "l", "\u0250\u0303", " ", "\u02ccm", "u", "n", "d", "o", ","]}

    def _run(self, tmp: Path, *extra: str):
        src = tmp / "metadata.jsonl"
        src.write_text(json.dumps(self.ROW, ensure_ascii=False) + "\n", encoding="utf-8")
        args = ["-i", str(src), "-o", str(tmp / "out"), "-l", "pt-PT", "--phoneme-type", "graphemes",
                "--alphabet", "unicode", "--skip-audio", "--max-workers", "1", "--phonevits",
                "--phonemes-column", "phones", *extra]
        with patch.object(preprocess.workers, "Process", multiprocessing.get_context("fork").Process):
            return click.testing.CliRunner().invoke(preprocess.cli, args)

    def test_items_become_specials_and_segments(self):
        with TemporaryDirectory() as tmp:
            result = self._run(Path(tmp))
            self.assertEqual(result.exit_code, 0, result.output)
            rows, config = _outputs(Path(tmp))
        inventory = ["d", "l", "m", "n", "o", "u", "\u0250\u0303"]
        self.assertEqual(config["ctc_segments"], inventory)
        row = rows[0]
        self.assertEqual(row["phone_ids"], [1, 5, 4, 4, 4, 3, 6, 4, 4, 4, 4, 4, 7, 2])
        self.assertEqual(row["segment_index"], [-1, -1, 4, 1, 6, -1, -1, 2, 5, 3, 0, 4, -1, -1])
        self.assertEqual(row["word_spans"], [{"text": [1, 4], "phone": [1, 5]}, {"text": [5, 11], "phone": [6, 13]}])

    def test_the_phoneme_ids_column_is_the_teacher_input(self):
        with TemporaryDirectory() as tmp:
            self._run(Path(tmp))
            rows, _ = _outputs(Path(tmp))
        self.assertEqual(rows[0]["teacher_ids"], [1, 0, 9, 2])

    def test_a_teacher_config_tokenizes_a_row_without_the_column(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "vits").mkdir()
            vits = _run(tmp / "vits")
            self.assertEqual(vits.exit_code, 0, vits.output)
            row = {k: v for k, v in self.ROW.items() if k != "phoneme_ids"}
            row.update(text="O gato dorme.", phones=list("o gato dorme."))
            src = tmp / "metadata.jsonl"
            src.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
            args = ["-i", str(src), "-o", str(tmp / "out"), "-l", "pt-PT", "--phoneme-type", "graphemes",
                    "--alphabet", "unicode", "--skip-audio", "--max-workers", "1", "--phonevits",
                    "--phonemes-column", "phones", "--teacher-config", str(tmp / "vits" / "out" / "config.json")]
            with patch.object(preprocess.workers, "Process", multiprocessing.get_context("fork").Process):
                result = click.testing.CliRunner().invoke(preprocess.cli, args)
            self.assertEqual(result.exit_code, 0, result.output)
            rows = [json.loads(line) for line in (tmp / "out" / "dataset.jsonl").read_text("utf-8").splitlines()]
        # the ids of the VITS tokenization of "O gato dorme." in DEV_JSONL
        self.assertEqual(rows[0]["teacher_ids"], [1, 0, 13, 0, 3, 0, 8, 0, 5, 0, 16, 0, 13, 0, 3, 0, 6, 0, 13, 0, 14,
                                                  0, 11, 0, 7, 0, 4, 0, 2])


class TestMarksAndTeacher(unittest.TestCase):
    """One symbol per item and pre-grouped items give the same row."""

    # the teacher map holds the parts of i + U+032F, not the segment
    TEACHER_MAP = {"_": 0, "^": 1, "$": 2, " ": 3, "\u02c8": 4, "s": 5, "e": 6, "i": 7, "\u032f": 8}
    PER_SYMBOL = ["\u02c8", "s", "e", "i", "\u032f", "s"]
    GROUPED = ["\u02c8", "s", "e", "i\u032f", "s"]

    def _run(self, tmp: Path, phones, *extra: str):
        (tmp / "vits").mkdir()
        vits = _run(tmp / "vits")
        self.assertEqual(vits.exit_code, 0, vits.output)
        teacher = json.loads((tmp / "vits" / "out" / "config.json").read_text("utf-8"))
        teacher["phoneme_id_map"] = self.TEACHER_MAP
        (tmp / "teacher.json").write_text(json.dumps(teacher), encoding="utf-8")
        src = tmp / "metadata.jsonl"
        src.write_text(json.dumps({"text": "seis", "audio": "a.wav", "phones": phones}, ensure_ascii=False) + "\n",
                       encoding="utf-8")
        args = ["-i", str(src), "-o", str(tmp / "out"), "-l", "pt-PT", "--phoneme-type", "graphemes",
                "--alphabet", "unicode", "--skip-audio", "--max-workers", "1", "--phonevits",
                "--phonemes-column", "phones", "--teacher-config", str(tmp / "teacher.json"), *extra]
        with patch.object(preprocess.workers, "Process", multiprocessing.get_context("fork").Process):
            return click.testing.CliRunner().invoke(preprocess.cli, args)

    def _row(self, phones):
        with TemporaryDirectory() as tmp:
            result = self._run(Path(tmp), phones)
            self.assertEqual(result.exit_code, 0, result.output)
            rows, config = _outputs(Path(tmp))
        return rows[0], config, result.output

    def test_a_mark_item_joins_its_base_and_both_forms_agree(self):
        per_symbol, config_a, _ = self._row(self.PER_SYMBOL)
        grouped, config_b, _ = self._row(self.GROUPED)
        self.assertEqual(config_a["ctc_segments"], ["e", "i\u032f", "s"])
        self.assertEqual(config_b["ctc_segments"], config_a["ctc_segments"])
        # BOS, stress, s e i-with-mark s, EOS
        self.assertEqual(per_symbol["phone_ids"], [1, 5, 4, 4, 4, 4, 2])
        self.assertEqual(per_symbol["segment_index"], [-1, -1, 2, 0, 1, 2, -1])
        for key in ("phone_ids", "segment_index", "teacher_ids"):
            self.assertEqual(per_symbol[key], grouped[key])

    def test_teacher_ids_map_each_code_point_of_a_split_segment(self):
        row, _, _ = self._row(self.GROUPED)
        codes = [self.TEACHER_MAP[c] for c in "\u02c8sei\u032fs"]
        # BOS, a pad before each id and EOS: the layout of the VITS tokenization
        self.assertEqual(row["teacher_ids"], [1, 0] + [i for code in codes for i in (code, 0)] + [2])

    def test_an_unreadable_item_fails_the_run_and_is_counted(self):
        phones = ["\u02d0", "s", "e", " ", "\u02d0"]
        with TemporaryDirectory() as tmp:
            result = self._run(Path(tmp), phones)
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("'\u02d0' x2", result.output)
        self.assertIn("--allow-unreadable", result.output)

    def test_allow_unreadable_drops_the_items_and_reports_the_count(self):
        with TemporaryDirectory() as tmp:
            result = self._run(Path(tmp), ["\u02d0", "s", "e"], "--allow-unreadable",
                               "--allow-teacher-gaps")
            self.assertEqual(result.exit_code, 0, result.output)
            rows, _ = _outputs(Path(tmp))
        self.assertEqual(rows[0]["phone_ids"], [1, 4, 4, 2])
        self.assertIn("1 unreadable phone items dropped", result.output)

    def test_a_teacher_that_lacks_a_code_point_fails_the_run(self):
        with TemporaryDirectory() as tmp:
            result = self._run(Path(tmp), ["s", "e", "x"])
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("'x' x1", result.output)
        self.assertIn("--allow-teacher-gaps", result.output)

    def test_allow_teacher_gaps_drops_the_code_point_but_allow_unreadable_does_not(self):
        with TemporaryDirectory() as tmp:
            result = self._run(Path(tmp), ["s", "e", "x"], "--allow-unreadable")
        self.assertNotEqual(result.exit_code, 0)
        with TemporaryDirectory() as tmp:
            result = self._run(Path(tmp), ["s", "e", "x"], "--allow-teacher-gaps")
            self.assertEqual(result.exit_code, 0, result.output)
            rows, _ = _outputs(Path(tmp))
        self.assertEqual(rows[0]["teacher_ids"], [1, 0, 5, 0, 6, 0, 2])

    def test_punctuation_that_the_teacher_lacks_passes_without_a_flag(self):
        with TemporaryDirectory() as tmp:
            result = self._run(Path(tmp), ["s", "e", "?"])
            self.assertEqual(result.exit_code, 0, result.output)
            rows, _ = _outputs(Path(tmp))
        self.assertEqual(rows[0]["teacher_ids"], [1, 0, 5, 0, 6, 0, 2])

    def test_the_equal_vector_line_is_printed_when_no_pair_exists(self):
        _, _, output = self._row(self.GROUPED)
        self.assertIn("PhoneVITS segments with an equal feature vector: 0 groups: none", output)

    def test_the_equal_vector_line_names_the_pairs(self):
        with patch("phoonnx_train.phonevits.units.equal_vector_pairs", return_value=[["e", "s"], ["i\u032f", "s"]]):
            _, _, output = self._row(self.GROUPED)
        self.assertIn("PhoneVITS segments with an equal feature vector: 2 groups: e s; i\u032f s", output)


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
                with patch.object(preprocess.workers, "Process", multiprocessing.get_context("fork").Process):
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
            row = {"phoneme_ids": [1, 4, 4, 4, 2][:len(text_ids) + 1],
                   "audio_norm_path": str(tmp / "a.pt"), "audio_spec_path": str(tmp / "s.pt")}
            if phonevits:
                row.update(text_ids=text_ids, phone_ids=row["phoneme_ids"], word_spans=spans,
                           segment_index=[-1, 7, 8, 9, -1][:len(text_ids) + 1], teacher_ids=[1, 0, 9, 2][:len(text_ids)])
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
        self.assertEqual(batch.phone_ids.tolist(), [[1, 4, 4, 4, 2], [1, 4, 4, 4, 0]])
        self.assertEqual(batch.phone_lengths.tolist(), [5, 4])
        # a padded position has no segment
        self.assertEqual(batch.phone_segments.tolist(), [[-1, 7, 8, 9, -1], [-1, 7, 8, 9, -1]])
        self.assertEqual(batch.teacher_ids.tolist(), [[1, 0, 9, 2], [1, 0, 9, 0]])
        self.assertEqual(batch.teacher_lengths.tolist(), [4, 3])
        self.assertEqual(batch.word_spans, [[{"text": [1, 3], "phone": [1, 4]}], None])

    def test_rows_without_the_fields_give_none(self):
        from phoonnx_train.vits.dataset import UtteranceCollate
        with TemporaryDirectory() as tmp:
            dataset = self._utterances(Path(tmp), phonevits=False)
            batch = UtteranceCollate(False, 8192)([dataset[0], dataset[1]])
        self.assertEqual((batch.text_ids, batch.phone_ids, batch.word_spans, batch.teacher_ids),
                         (None, None, None, None))
        self.assertEqual(batch.phoneme_ids.tolist(), [[1, 4, 4, 4, 2], [1, 4, 4, 4, 0]])

    def test_a_batch_with_some_phonevits_rows_raises(self):
        from phoonnx_train.vits.dataset import UtteranceCollate
        with TemporaryDirectory() as tmp:
            with_fields = self._utterances(Path(tmp), phonevits=True)[0]
            without = self._utterances(Path(tmp), phonevits=False)[1]
            with self.assertRaisesRegex(ValueError, "1 of 2 rows in the batch have no PhoneVITS fields"):
                UtteranceCollate(False, 8192)([with_fields, without])
