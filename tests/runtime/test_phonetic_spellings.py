"""The phonetic spellings table of a voice."""
import logging
from dataclasses import replace

import pytest

from phoonnx.spellings import USER_SPELLINGS_DIR_ENV
from phoonnx.voice import PhoneticSpellings
from tests.runtime.test_hooks import voice


@pytest.fixture(autouse=True)
def no_user_directory(monkeypatch):
    monkeypatch.delenv(USER_SPELLINGS_DIR_ENV, raising=False)


def a_locale(tmp_path, rows, lang="en-US"):
    """A folder of tables, as ``from_lang`` takes in ``locale_path``."""
    folder = tmp_path / "locale" / lang
    folder.mkdir(parents=True)
    (folder / "phonetic_spellings.txt").write_text(rows, encoding="utf-8")
    return str(tmp_path / "locale")


def test_from_path_skips_blank_lines_comments_and_trailing_newline(tmp_path):
    spellings_file = tmp_path / "phonetic_spellings.txt"
    spellings_file.write_text(
        "foo:fuh\n"
        "\n"
        "# a comment line\n"
        "bar:bahr\n"
    )
    ps = PhoneticSpellings.from_path(str(spellings_file))
    assert ps.replacements == {"foo": "fuh", "bar": "bahr"}


def test_from_path_skips_malformed_line_and_warns(tmp_path):
    from unittest.mock import patch

    spellings_file = tmp_path / "phonetic_spellings.txt"
    spellings_file.write_text(
        "foo:fuh\n"
        "this line has no colon\n"
        "bar:bahr\n"
    )
    with patch("scriptconv.spellings.LOG") as mock_log:
        ps = PhoneticSpellings.from_path(str(spellings_file))
    assert ps.replacements == {"foo": "fuh", "bar": "bahr"}
    assert mock_log.warning.called
    assert "malformed" in str(mock_log.warning.call_args).lower()


# -- user spellings directory ------------------------------------------------------------

def test_user_spellings_are_applied_over_the_locale_ones(tmp_path):
    locale = a_locale(tmp_path, "OpenVoiceOS: Open Voice O S\nmycroft: maicroft\n")
    packaged = PhoneticSpellings.from_lang("en-US", locale).replacements
    assert packaged == {"OpenVoiceOS": "Open Voice O S", "mycroft": "maicroft"}
    word = next(iter(packaged))
    (tmp_path / "en.txt").write_text(f"{word}: my spelling\nThalovant: Talovant\n")
    ps = PhoneticSpellings.from_lang("en-US", locale, user_dir=str(tmp_path))
    assert ps.replacements[word] == "my spelling"
    assert ps.replacements["Thalovant"] == "Talovant"
    assert set(packaged) <= set(ps.replacements), "the rest of the locale file is kept"
    assert ps.apply("Say Thalovant now") == "Say Talovant now"


def test_the_full_tag_overrides_the_primary_language(tmp_path):
    (tmp_path / "en.txt").write_text("tomato: generic\nfoo: only primary\n")
    (tmp_path / "en-US.txt").write_text("tomato: american\n")
    ps = PhoneticSpellings.from_lang("en-US", user_dir=str(tmp_path))
    assert ps.replacements["tomato"] == "american"
    assert ps.replacements["foo"] == "only primary"
    assert PhoneticSpellings.from_lang("en-GB", user_dir=str(tmp_path)).replacements["tomato"] == "generic"


def test_a_language_with_only_a_user_file_still_gets_spellings(tmp_path):
    (tmp_path / "xx.txt").write_text("hello: bonjour\n")
    ps = PhoneticSpellings.from_lang("xx-YY", user_dir=str(tmp_path))
    assert ps.replacements == {"hello": "bonjour"}


def test_the_environment_variable_points_at_the_directory(tmp_path, monkeypatch):
    (tmp_path / "en.txt").write_text("zzword: zed word\n")
    monkeypatch.setenv("PHOONNX_PHONETIC_SPELLINGS_DIR", str(tmp_path))
    assert PhoneticSpellings.from_lang("en-US").replacements["zzword"] == "zed word"
    monkeypatch.delenv("PHOONNX_PHONETIC_SPELLINGS_DIR")
    assert "zzword" not in PhoneticSpellings.from_lang("en-US").replacements


@pytest.mark.parametrize("locale, user_dir", [
    (None, None), (None, ""), (None, "empty"), (None, "missing"), ("missing", None), ("empty", None),
    ("no table in the folder", None)])
def test_a_language_with_nothing_anywhere_has_an_empty_table(tmp_path, locale, user_dir):
    (tmp_path / "empty").mkdir()
    (tmp_path / "no table in the folder" / "xx").mkdir(parents=True)
    paths = {name: str(tmp_path / name) for name in ("empty", "missing", "no table in the folder")}
    ps = PhoneticSpellings.from_lang("xx-YY", paths.get(locale), paths.get(user_dir, user_dir))
    assert ps.replacements == {}
    assert ps.apply("OpenVoiceOS") == "OpenVoiceOS"


def test_a_user_entry_overrides_a_locale_entry_that_differs_only_in_case(tmp_path):
    locale = a_locale(tmp_path, "OpenVoiceOS: Open Voice O S\n")
    assert "OpenVoiceOS" in PhoneticSpellings.from_lang("en-US", locale).replacements
    (tmp_path / "en.txt").write_text("openvoiceos: user wins\n")
    ps = PhoneticSpellings.from_lang("en-US", locale, user_dir=str(tmp_path))
    assert ps.apply("I use OpenVoiceOS daily") == "I use user wins daily"
    assert "OpenVoiceOS" not in ps.replacements


def test_an_undecodable_user_file_is_skipped_and_the_locale_spellings_stay(tmp_path):
    from unittest.mock import patch

    locale = a_locale(tmp_path, "OpenVoiceOS: Open Voice O S\n")
    (tmp_path / "en.txt").write_bytes(b"caf\xe9: kafay\n")
    with patch("scriptconv.spellings.LOG") as mock_log:
        ps = PhoneticSpellings.from_lang("en-US", locale, user_dir=str(tmp_path))
    assert ps.replacements == {"OpenVoiceOS": "Open Voice O S"}
    assert mock_log.warning.called
    assert "en.txt" in str(mock_log.warning.call_args)


def test_a_user_file_saved_with_a_byte_order_mark_still_overrides(tmp_path):
    (tmp_path / "en.txt").write_bytes("zzword: zed word\n".encode("utf-8-sig"))
    ps = PhoneticSpellings.from_lang("en-US", user_dir=str(tmp_path))
    assert ps.apply("say zzword") == "say zed word"


def test_a_user_entry_removes_only_the_entries_the_case_insensitive_match_would_hit(tmp_path):
    packaged = tmp_path / "packaged" / "de"
    packaged.mkdir(parents=True)
    (packaged / "phonetic_spellings.txt").write_text("Straße: Schtrasse\n")
    user = tmp_path / "user"
    user.mkdir()
    (user / "de.txt").write_text("STRASSE: Strasse\n")
    ps = PhoneticSpellings.from_lang("de", locale_path=str(tmp_path / "packaged"), user_dir=str(user))
    assert ps.replacements == {"Straße": "Schtrasse", "STRASSE": "Strasse"}
    assert ps.apply("die Straße") == "die Schtrasse"


@pytest.mark.parametrize("lang", ["ca-ES", "en-US", "gl-ES", "pt-PT", "pt"])
def test_no_word_is_respelled_without_a_table(lang):
    ps = PhoneticSpellings.from_lang(lang)
    assert ps.apply("OpenVoiceOS and mycroft") == "OpenVoiceOS and mycroft"


def test_the_user_rows_stay_when_the_locale_has_no_folder_for_the_language(tmp_path):
    locale = a_locale(tmp_path, "cab: coche\n", lang="eu")
    (tmp_path / "en.txt").write_text("cab: taxi\n")
    assert PhoneticSpellings.from_lang("en-US", locale, user_dir=str(tmp_path)).replacements == {"cab": "taxi"}


def test_an_empty_user_directory_argument_turns_off_the_environment_variable(tmp_path, monkeypatch):
    (tmp_path / "en.txt").write_text("cab: taxi\n")
    monkeypatch.setenv(USER_SPELLINGS_DIR_ENV, str(tmp_path))
    assert PhoneticSpellings.from_lang("en-US", user_dir="").replacements == {}


def test_an_empty_user_directory_name_does_not_read_the_current_directory(tmp_path, monkeypatch):
    (tmp_path / "en.txt").write_text("cab: taxi\n")
    monkeypatch.chdir(tmp_path)
    assert PhoneticSpellings.from_lang("en-US", user_dir="").replacements == {}
    monkeypatch.setenv(USER_SPELLINGS_DIR_ENV, "")
    assert PhoneticSpellings.from_lang("en-US").replacements == {}


def test_the_user_directory_argument_wins_over_the_environment_variable(tmp_path, monkeypatch):
    for name in ("env", "arg"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "en.txt").write_text(f"cab: {name}\n{name}word: x\n")
    monkeypatch.setenv(USER_SPELLINGS_DIR_ENV, str(tmp_path / "env"))
    assert PhoneticSpellings.from_lang("en-US").replacements == {"cab": "env", "envword": "x"}
    ps = PhoneticSpellings.from_lang("en-US", user_dir=str(tmp_path / "arg"))
    assert ps.replacements == {"cab": "arg", "argword": "x"}


def test_a_voice_with_no_user_table_has_no_spellings():
    assert voice().phonetic_spellings is None


def test_a_voice_takes_the_user_table_of_its_language(tmp_path, monkeypatch):
    (tmp_path / "en.txt").write_text("cab: taxi\n")
    monkeypatch.setenv(USER_SPELLINGS_DIR_ENV, str(tmp_path))
    spoken = voice()
    assert spoken.phonetic_spellings == PhoneticSpellings({"cab": "taxi"})
    assert ["".join(u.symbols) for u in spoken.prepare("a cab")] == ["a taxi"]


def test_a_voice_keeps_the_table_of_the_caller_when_the_user_has_none():
    table = PhoneticSpellings({"cab": "taxi"})
    assert replace(voice(), phonetic_spellings=table).phonetic_spellings is table


def test_the_user_table_replaces_the_table_of_the_caller(tmp_path, monkeypatch):
    (tmp_path / "en.txt").write_text("cab: taxi\n")
    monkeypatch.setenv(USER_SPELLINGS_DIR_ENV, str(tmp_path))
    own = replace(voice(), phonetic_spellings=PhoneticSpellings({"cab": "coach"}))
    assert own.phonetic_spellings == PhoneticSpellings({"cab": "taxi"})
