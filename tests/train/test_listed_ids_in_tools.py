"""The tools read a phoneme_id_map that gives a symbol no id or several ids, or two symbols one id."""
import json
import sys
from pathlib import Path

import pytest

from phoonnx.tokenizer import TTSTokenizer, Vocabulary

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))
from card_examples import frontend  # noqa: E402

_ONE = {"_": 0, "#": 1, "|": 2, "a": 3, "b": 4, ",": 5, " ": 6}
MAPS = {
    "no id and a shared id": {**_ONE, "ˈ": [], ":": 5, ";": 5},
    "several ids": {**_ONE, ",": [1, 2], "ˈ": []},
}


def _config(id_map, **extra):
    return {"phoonnx_version": "1.0", "phoneme_type": "gruut", "alphabet": "ipa", "phoneme_id_map": id_map,
            "pad": "_", "blank": "#", "bos": None, "eos": None, "add_blank_char": False, "add_blank_word": False,
            "use_eos_bos": False, "blank_at_start": False, "blank_at_end": False, **extra}


@pytest.mark.parametrize("extra", [{}, {"add_blank_char": True, "blank_at_start": True, "blank_at_end": True},
                                   {"blank_at_start": True}, {"use_eos_bos": True, "bos": "a", "eos": "b"}])
@pytest.mark.parametrize("name", MAPS)
def test_the_card_example_gives_the_ids_of_the_tokenizer(name, extra):
    config = _config(MAPS[name], **extra)
    phonemes = list("ˈab, a")
    scope = {"config": config, "phonemes": phonemes}
    exec(frontend.ids(config, piper=False)[0], scope)
    assert scope["ids"] == TTSTokenizer.from_phoonnx_config(config).tokenize(phonemes)


def test_the_card_example_folds_a_compound_of_a_map_with_no_id():
    config = _config({**MAPS["several ids"], "ab": 7})
    scope = {"config": config, "phonemes": list("ˈab, a")}
    exec(frontend.ids(config, piper=False)[0], scope)
    assert scope["ids"] == [7, 1, 2, 6, 3]


def test_the_teacher_of_a_phonevits_model_skips_a_symbol_with_no_id(tmp_path):
    from phoonnx_train.phonevits.warmstart import _config_symbols

    path = tmp_path / "config.json"
    path.write_text(json.dumps({"phoneme_id_map": MAPS["no id and a shared id"]}), encoding="utf-8")
    assert _config_symbols(path) == {**_ONE, ":": 5, ";": 5}


@pytest.mark.parametrize("name", MAPS)
def test_features_names_each_id_by_its_first_symbol(name):
    from phoonnx_train.features_json import id_symbols

    comma = {} if name == "several ids" else {5: ","}  # "," of that map gives the ids of "#" and "|"
    assert id_symbols(MAPS[name]) == {0: "_", 1: "#", 2: "|", 3: "a", 4: "b", **comma, 6: " "}


def test_a_shared_id_is_named_by_its_first_symbol():
    vocabulary = Vocabulary(char2idx={",": 5, "ɡ": 7, ";": 5, ":": 5, "g": 7, "ˈ": []})
    assert vocabulary.idx2char == {5: ",", 7: "ɡ"}


@pytest.mark.parametrize("name", MAPS)
def test_prev_config_keeps_an_empty_and_a_listed_entry(tmp_path, name):
    from click.testing import CliRunner
    from phoonnx_train import preprocess

    prev = tmp_path / "prev.json"
    id_map = {**MAPS[name], "h": [7], "i": 8}
    prev.write_text(json.dumps({"phoneme_id_map": id_map, "num_symbols": 9}), encoding="utf-8")
    (tmp_path / "a.jsonl").write_text(json.dumps({"text": "hi", "audio": "a.wav"}) + "\n", encoding="utf-8")
    result = CliRunner().invoke(preprocess.cli, [
        "-i", str(tmp_path / "a.jsonl"), "-o", str(tmp_path / "out"), "-l", "en", "--skip-audio",
        "--phoneme-type", "graphemes", "--alphabet", "unicode", "--prev-config", str(prev),
        "--max-workers", "1"], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    written = json.loads((tmp_path / "out" / "config.json").read_text(encoding="utf-8"))
    assert written["phoneme_id_map"] == {**id_map, "h": 7}


@pytest.mark.parametrize("name", MAPS)
def test_a_resume_of_a_fine_tune_keeps_the_listed_entries(tmp_path, name):
    from click.testing import CliRunner
    from phoonnx_train import preprocess

    prev = tmp_path / "prev.json"
    id_map = {**MAPS[name], "h": 7, "i": 8}
    prev.write_text(json.dumps({"phoneme_id_map": id_map, "num_symbols": 9}), encoding="utf-8")
    rows = [{"text": "hi", "audio": "a.wav"}, {"text": "ab", "audio": "b.wav"}]
    args = ["-i", str(tmp_path / "a.jsonl"), "-o", str(tmp_path / "out"), "-l", "en", "--skip-audio",
            "--phoneme-type", "graphemes", "--alphabet", "unicode", "--prev-config", str(prev),
            "--max-workers", "1"]
    for count, extra in ((1, []), (2, ["--resume"])):
        (tmp_path / "a.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[:count]), encoding="utf-8")
        result = CliRunner().invoke(preprocess.cli, args + extra, catch_exceptions=False)
        assert result.exit_code == 0, result.output
    written = json.loads((tmp_path / "out" / "config.json").read_text(encoding="utf-8"))
    assert written["phoneme_id_map"] == id_map
    assert len((tmp_path / "out" / "dataset.jsonl").read_text(encoding="utf-8").splitlines()) == 2
