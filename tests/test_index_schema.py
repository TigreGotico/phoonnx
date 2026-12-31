import json
import unittest
from dataclasses import fields
from typing import Callable, Dict, List, Optional, Set, Tuple
from unittest.mock import patch

import pytest

from phoonnx import index_schema
from phoonnx.index_schema import (KNOWN_FIELDS, REQUIRED_FIELDS, _describes,
                                  validate_entry, validate_index_file)
from phoonnx.model_manager import TTSModelInfo, TTSModelManager


class TestSchemaMatchesLoader(unittest.TestCase):
    """The schema is read off TTSModelInfo, so the two cannot drift apart."""

    def test_known_fields_are_the_dataclass_fields(self):
        self.assertEqual(KNOWN_FIELDS, {f.name for f in fields(TTSModelInfo)})

    def test_required_fields_are_the_ones_without_defaults(self):
        self.assertEqual(REQUIRED_FIELDS, {"voice_id", "lang", "model_url"})


class TestBundledIndexFiles(unittest.TestCase):
    """Every voice-index file phoonnx ships must satisfy the schema."""

    def test_every_bundled_index_file_validates(self):
        index_files = TTSModelManager.voice_index_files()
        self.assertGreater(len(index_files), 0)
        problems = []
        for path in index_files:
            problems += validate_index_file(path)
        self.assertEqual(problems, [], "\n".join(problems))

    def test_private_repo_voice_is_not_in_the_index(self):
        """The repo of this voice, TigreGotico/phoonnx_pt-PT_miro_tugaphone, is private, so its
        download fails for every user. Add the entry back only when the repo is public."""
        private_id = "OpenVoiceOS/phoonnx_pt-PT_miro_tugaphone"
        for path in TTSModelManager.voice_index_files():
            index = json.loads(path.read_text(encoding="utf-8"))
            self.assertFalse(private_id in index, f"{private_id} is in {path.name}")

    def test_every_bundled_entry_loads_into_the_dataclass(self):
        for path in TTSModelManager.voice_index_files():
            with open(path, encoding="utf-8") as f:
                index = json.load(f)
            for voice_id, entry in index.items():
                with self.subTest(index=path.name, voice=voice_id):
                    TTSModelInfo(**entry)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="phoonnx#1422")
@pytest.mark.parametrize("engine", ["f5tts", "mosstts"])
def test_a_voice_that_only_clones_says_that_it_needs_a_reference(engine):
    """The adapter of each engine here refuses a request with no reference clip."""
    entries = {voice_id: entry for path in TTSModelManager.voice_index_files()
               for voice_id, entry in json.loads(path.read_text(encoding="utf-8")).items()
               if entry.get("engine") == engine}
    assert entries
    assert [voice_id for voice_id, entry in entries.items() if entry.get("requires_reference") is not True] == []


def _bcp47_case(tag):
    """Language lower case, script title case, region upper case; a private-use tail as written."""
    head, sep, private = tag.partition("-x-")
    parts = head.split("-")
    cased = [parts[0].lower()]
    for part in parts[1:]:
        if len(part) == 4 and part.isalpha():
            part = part.title()
        elif len(part) == 2 and part.isalpha():
            part = part.upper()
        cased.append(part)
    return "-".join(cased) + sep + private


class TestIndexLanguageTags(unittest.TestCase):

    def test_every_language_tag_is_cased_as_bcp47(self):
        wrong = []
        for path in TTSModelManager.voice_index_files():
            with open(path, encoding="utf-8") as f:
                index = json.load(f)
            for voice_id, entry in index.items():
                for field in ("lang", "phonemizer_lang"):
                    tag = entry.get(field)
                    if tag and tag != _bcp47_case(tag):
                        wrong.append(f"{path.name} {voice_id} {field}={tag!r}")
                for tag in entry.get("langs") or []:
                    if tag != _bcp47_case(tag):
                        wrong.append(f"{path.name} {voice_id} langs item {tag!r}")
        self.assertEqual(wrong, [], "\n".join(wrong))


class TestValidateEntry(unittest.TestCase):

    def _entry(self, **overrides):
        entry = {"voice_id": "org/voice", "lang": "pt-PT",
                 "model_url": "https://example.invalid/model.onnx"}
        entry.update(overrides)
        return entry

    def test_minimal_entry_is_valid(self):
        self.assertEqual(validate_entry("org/voice", self._entry()), [])

    def test_langs_that_start_with_lang_are_valid(self):
        self.assertEqual(validate_entry("org/voice", self._entry(langs=["pt-PT", "gl", "mwl"])), [])

    def test_langs_must_start_with_lang(self):
        problems = validate_entry("org/voice", self._entry(langs=["gl", "pt-PT"]))
        self.assertEqual(problems, ["org/voice: langs must start with lang 'pt-PT', got ['gl', 'pt-PT']"])

    def test_empty_langs_is_rejected(self):
        problems = validate_entry("org/voice", self._entry(langs=[]))
        self.assertEqual(problems, ["org/voice: langs must start with lang 'pt-PT', got []"])

    def test_langs_must_not_repeat_a_tag(self):
        problems = validate_entry("org/voice", self._entry(langs=["pt-PT", "gl", "gl"]))
        self.assertEqual(problems, ["org/voice: langs names 'gl' more than once"])

    def test_langs_item_must_be_a_language_tag(self):
        problems = validate_entry("org/voice", self._entry(langs=["pt-PT", "not a tag!"]))
        self.assertEqual(len(problems), 1)
        self.assertIn("langs holds 'not a tag!'", problems[0])

    def test_langs_must_be_a_list_of_strings(self):
        problems = validate_entry("org/voice", self._entry(langs="pt-PT"))
        self.assertEqual(len(problems), 1)
        self.assertIn("field 'langs' has 'pt-PT'", problems[0])

    def test_unknown_field_is_rejected(self):
        problems = validate_entry("org/voice", self._entry(vocoder_ulr="x"))
        self.assertEqual(len(problems), 1)
        self.assertIn("unknown field 'vocoder_ulr'", problems[0])

    def test_missing_required_field_is_rejected(self):
        entry = self._entry()
        del entry["model_url"]
        problems = validate_entry("org/voice", entry)
        self.assertEqual(len(problems), 1)
        self.assertIn("missing required field 'model_url'", problems[0])

    def test_wrong_scalar_type_is_rejected(self):
        problems = validate_entry("org/voice", self._entry(requires_reference="yes"))
        self.assertEqual(len(problems), 1)
        self.assertIn("'requires_reference'", problems[0])

    def test_wrong_mapping_type_is_rejected(self):
        problems = validate_entry(
            "org/voice", self._entry(aux_model_urls="https://example.invalid/a.onnx"))
        self.assertEqual(len(problems), 1)
        self.assertIn("'aux_model_urls'", problems[0])

    def test_mapping_with_wrong_value_type_is_rejected(self):
        problems = validate_entry("org/voice", self._entry(vocab_override={"a": "1"}))
        self.assertEqual(len(problems), 1)
        self.assertIn("'vocab_override'", problems[0])

    def test_value_outside_an_enum_is_rejected(self):
        problems = validate_entry("org/voice", self._entry(phoneme_type="esspeak"))
        self.assertEqual(len(problems), 1)
        self.assertIn("'phoneme_type'", problems[0])

    def test_value_inside_an_enum_is_accepted(self):
        self.assertEqual(validate_entry("org/voice", self._entry(phoneme_type="espeak")), [])

    def test_null_is_accepted_for_optional_fields(self):
        self.assertEqual(validate_entry("org/voice", self._entry(vocoder_url=None)), [])

    def test_unparseable_language_tag_is_rejected(self):
        problems = validate_entry("org/voice", self._entry(lang="not a language"))
        self.assertTrue(any("usable language tag" in p for p in problems), problems)

    def test_phonemizer_lang_is_checked_too(self):
        problems = validate_entry("org/voice", self._entry(phonemizer_lang="!!"))
        self.assertTrue(any("usable language tag" in p for p in problems), problems)

    def test_voice_id_must_match_its_key(self):
        problems = validate_entry("org/voice", self._entry(voice_id="org/other"))
        self.assertEqual(len(problems), 1)
        self.assertIn("does not match the key", problems[0])


class TestLicenceFields(unittest.TestCase):

    SPDX = ["MIT", "Apache-2.0", "GPL-3.0-only", "GPL-3.0-or-later", "LGPL-3.0-only",
            "BSD-3-Clause", "CC0-1.0", "CC-BY-4.0", "CC-BY-NC-4.0", "CC-BY-SA-4.0",
            "CC-BY-NC-SA-4.0", "CC-BY-NC-ND-4.0", "CC-BY-3.0", "GPL-2.0-only", "Unlicense"]
    CARD = "https://huggingface.co/org/repo/blob/0123456789abcdef0123456789abcdef01234567/README.md"

    def _problems(self, **fields):
        entry = {"voice_id": "org/voice", "lang": "pt-PT",
                 "model_url": "https://example.invalid/model.onnx", **fields}
        return validate_entry("org/voice", entry)

    def test_a_license_is_an_spdx_id_or_other(self):
        for license in self.SPDX:
            with self.subTest(license=license):
                self.assertEqual(self._problems(license=license, license_source=self.CARD), [])
        self.assertEqual(self._problems(license="other", license_source=self.CARD), [])
        self.assertEqual(self._problems(license="MIT"), [])
        self.assertEqual(len(self._problems(license="mit license")), 1)
        self.assertEqual(len(self._problems(license="mit")), 1)
        self.assertEqual(len(self._problems(license="OpenRAIL", license_source=self.CARD)), 1)

    def test_other_needs_a_source(self):
        self.assertEqual(self._problems(license="other"),
                         ["org/voice: license 'other' needs a license_source"])

    def test_license_source_is_an_http_url(self):
        self.assertEqual(self._problems(license="MIT", license_source="http://example.invalid/LICENSE"), [])
        self.assertEqual(self._problems(license="MIT", license_source="README.md"),
                         ["org/voice: license_source is 'README.md', expected an http(s) URL"])
        for bad in ("http://", "https://e.com/ a", "ftp://x/y", "https://[::1", "http://[x]/"):
            with self.subTest(source=bad):
                self.assertEqual(len(self._problems(license="MIT", license_source=bad)), 1)

    def test_a_source_needs_a_license(self):
        self.assertEqual(self._problems(license_source=self.CARD),
                         ["org/voice: license_source needs a license"])

    def test_null_licence_fields_load_and_round_trip(self):
        self.assertEqual(self._problems(license=None, license_source=None), [])
        for path in TTSModelManager.voice_index_files()[:3]:
            with open(path, encoding="utf-8") as f:
                voice_id, entry = next(iter(json.load(f).items()))
            with self.subTest(voice=voice_id):
                d = TTSModelInfo(**entry).to_dict()
                self.assertEqual((d["license"], d["license_source"]),
                                 (entry.get("license"), entry.get("license_source")))
                self.assertEqual(TTSModelInfo(**d).to_dict(), d)


class TestFutureFieldTypes(unittest.TestCase):
    """Adding a field to the dataclass must be all that a new field needs."""

    def _validate_with_field(self, name, annotation, value):
        entry = {"voice_id": "org/voice", "lang": "pt-PT",
                 "model_url": "https://example.invalid/model.onnx", name: value}
        with patch.dict(index_schema._FIELD_TYPES, {name: annotation}):
            return validate_entry("org/voice", entry)

    def test_a_list_field_validates_its_elements(self):
        self.assertEqual(self._validate_with_field("speaker_tags", List[str], ["a", "b"]), [])
        self.assertEqual(self._validate_with_field("speaker_tags", List[str], []), [])

    def test_a_list_field_rejects_a_wrong_element_type(self):
        problems = self._validate_with_field("speaker_tags", List[str], ["a", 1])
        self.assertEqual(len(problems), 1)
        self.assertIn("'speaker_tags'", problems[0])

    def test_a_list_field_rejects_a_non_sequence(self):
        problems = self._validate_with_field("speaker_tags", List[str], "a")
        self.assertEqual(len(problems), 1)
        self.assertIn("'speaker_tags'", problems[0])

    def test_optional_and_nested_sequences_are_described(self):
        self.assertTrue(_describes(None, Optional[List[str]]))
        self.assertTrue(_describes([{"a": "b"}], List[Dict[str, str]]))
        self.assertTrue(_describes([1, "a"], Tuple[int, str]))
        self.assertFalse(_describes([1], Tuple[int, str]))
        self.assertTrue(_describes(["a"], Set[str]))

    def test_an_annotation_shape_it_cannot_describe_says_so(self):
        with self.assertRaises(TypeError) as caught:
            _describes(None, Callable[[int], str])
        self.assertIn("index_schema cannot describe", str(caught.exception))

    def test_every_dataclass_annotation_in_use_is_describable(self):
        for name, annotation in index_schema._FIELD_TYPES.items():
            with self.subTest(field=name):
                _describes(object(), annotation)


class TestHubRevisions(unittest.TestCase):
    """Every Hub URL of an entry names a commit, wherever it sits in the entry."""

    SHA = "0123456789abcdef0123456789abcdef01234567"

    def _problems(self, **fields):
        entry = {"voice_id": "org/voice", "lang": "pt-PT",
                 "model_url": f"https://huggingface.co/org/repo/resolve/{self.SHA}/model.onnx", **fields}
        return validate_entry("org/voice", entry)

    def test_a_commit_revision_is_valid(self):
        self.assertEqual(self._problems(config_url=f"https://huggingface.co/org/repo/resolve/{self.SHA}/c.json"), [])

    def test_a_branch_revision_is_rejected(self):
        url = "https://huggingface.co/org/repo/resolve/main/config.json"
        self.assertEqual(self._problems(config_url=url),
                         [f"org/voice: {url} names revision 'main', expected a 40-hex commit sha"])

    def test_a_short_or_uppercase_sha_is_rejected(self):
        for rev in (self.SHA[:7], self.SHA.upper(), self.SHA + "0"):
            with self.subTest(rev=rev):
                self.assertEqual(len(self._problems(config_url=f"https://huggingface.co/o/r/resolve/{rev}/c.json")), 1)

    def test_nested_urls_are_checked(self):
        main = "https://huggingface.co/org/repo/resolve/main/x.onnx"
        self.assertEqual(len(self._problems(aux_model_urls={"decoder": main})), 1)
        self.assertEqual(len(self._problems(variants={"int8": {"model_url": main}})), 1)

    def test_a_raw_url_is_checked(self):
        self.assertEqual(len(self._problems(config_url="https://huggingface.co/org/repo/raw/v1.0/c.json")), 1)

    def test_a_url_off_the_hub_is_not_a_revision_question(self):
        self.assertEqual(self._problems(config_url="https://example.invalid/main/c.json"), [])


class TestValidateIndexFile(unittest.TestCase):

    def test_a_typo_in_a_scratch_index_is_caught(self):
        import tempfile
        index = {"org/voice": {"voice_id": "org/voice", "lang": "pt-PT",
                               "model_url": "https://example.invalid/model.onnx",
                               "phonemizer_langg": "pt"}}
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(index, f)
            path = f.name
        problems = validate_index_file(path)
        self.assertEqual(len(problems), 1)
        self.assertIn("unknown field 'phonemizer_langg'", problems[0])


class TestDiiTugaphoneEntry(unittest.TestCase):
    # The model owner sends these revisions; each one holds model.onnx and config.json of one checkpoint.
    PINS = {
        "OpenVoiceOS/phoonnx_pt-PT_dii_tugaphone": ("TigreGotico/phoonnx_pt-PT_dii_tugaphone",
                                                    "1c5c4006b20d2e84edfbca42c8fb4bfbddcf6693", "pt-PT"),
        "TigreGotico/phoonnx_pt-BR_dii_tugaphone": ("TigreGotico/phoonnx_pt-BR_dii_tugaphone",
                                                    "a87d8e3df035a2d137834586cc9fd3177360f5a7", "pt-BR"),
    }

    def test_files_are_pinned_to_one_revision(self):
        manager = TTSModelManager()
        manager.merge_default_voices()
        for voice_id, (repo, revision, lang) in self.PINS.items():
            with self.subTest(voice_id=voice_id):
                base = f"https://huggingface.co/{repo}/resolve/{revision}/"
                voice = manager.voices[voice_id]
                self.assertEqual((voice.model_url, voice.config_url), (base + "model.onnx", base + "config.json"))
                self.assertEqual((voice.lang, voice.engine, voice.phoneme_type, voice.license),
                                 (lang, "phoonnx", "tugaphone", "CC-BY-NC-ND-4.0"))
                self.assertEqual(voice.license_source, f"https://huggingface.co/{repo}")


class TestIberianDiiEntry(unittest.TestCase):
    REVISION = "7c51e360a0ad5aaf917e1ff168bd372348761edb"
    VOICE_ID = "TigreGotico/IberianVITS_dii_o2i"

    def test_files_are_pinned_to_one_revision(self):
        base = f"https://huggingface.co/{self.VOICE_ID}/resolve/{self.REVISION}/"
        manager = TTSModelManager()
        manager.merge_default_voices()
        voice = manager.voices[self.VOICE_ID]
        self.assertEqual((voice.model_url, voice.config_url), (base + "model.onnx", base + "config.json"))
        self.assertEqual((voice.lang, voice.engine, voice.license), ("pt-PT", "phoonnx", "CC-BY-NC-ND-4.0"))
        self.assertEqual(voice.license_source, f"https://huggingface.co/{self.VOICE_ID}")

    # The keys of lang_id_map in config.json at REVISION, in id order, without "und"
    # (id 0, IPA input): the 13 languages the voice was trained on.
    LANGS = ["pt-PT", "pt-BR", "gl", "es-ES", "es-CO", "ca", "an", "ast", "mwl", "eu",
             "ca-x-balear", "ca-x-occident", "ca-x-valencia"]

    def test_entry_lists_every_language_of_the_voice(self):
        manager = TTSModelManager()
        manager.merge_default_voices()
        self.assertEqual(manager.voices[self.VOICE_ID].langs, self.LANGS)

    def test_lookup_finds_the_voice_under_each_language(self):
        manager = TTSModelManager()
        manager.merge_default_voices()
        missing = [lang for lang in self.LANGS
                   if self.VOICE_ID not in [v.voice_id for v in manager.get_lang_voices(lang)]]
        self.assertEqual(missing, [])
        self.assertTrue(set(self.LANGS) <= set(manager.supported_langs))

    def test_voice_is_the_only_mirandese_voice(self):
        manager = TTSModelManager()
        manager.merge_default_voices()
        self.assertEqual([v.voice_id for v in manager.get_lang_voices("mwl")], [self.VOICE_ID])

    def test_plugin_picks_the_voice_for_mirandese(self):
        from phoonnx.opm import PhoonnxTTSPlugin
        with patch.object(TTSModelInfo, "download_model") as download:
            plugin = PhoonnxTTSPlugin(config={"lang": "mwl"})
        self.assertEqual(plugin.voice_info.voice_id, self.VOICE_ID)
        download.assert_not_called()

    def test_plugin_resolves_the_voice_for_galician(self):
        from phoonnx.opm import PhoonnxTTSPlugin
        with patch.object(TTSModelInfo, "download_model") as download:
            plugin = PhoonnxTTSPlugin(config={"lang": "gl", "voice": self.VOICE_ID})
        self.assertEqual(plugin.voice_info.voice_id, self.VOICE_ID)
        self.assertEqual(plugin.voice_info.model_url.split("/resolve/")[1],
                         f"{self.REVISION}/model.onnx")
        download.assert_not_called()


class TestMultilectDiiEntry(unittest.TestCase):
    REVISION = "2ac95f32c54459a9f83c13956226fd2a2939fc2c"
    VOICE_ID = "TigreGotico/phoonnx_pt-multilect_dii_tugaphone"

    def test_files_are_pinned_to_one_revision(self):
        base = f"https://huggingface.co/{self.VOICE_ID}/resolve/{self.REVISION}/"
        manager = TTSModelManager()
        manager.merge_default_voices()
        voice = manager.voices[self.VOICE_ID]
        self.assertEqual((voice.model_url, voice.config_url), (base + "model.onnx", base + "config.json"))
        self.assertEqual((voice.lang, voice.engine, voice.phoneme_type, voice.license),
                         ("pt-PT", "phoonnx", "tugaphone", "CC-BY-NC-ND-4.0"))
        self.assertEqual(voice.license_source, f"https://huggingface.co/{self.VOICE_ID}")


if __name__ == "__main__":
    unittest.main()
