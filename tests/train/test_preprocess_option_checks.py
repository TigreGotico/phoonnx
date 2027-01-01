"""The order in which preprocess refuses options: the first refusal is the one the user reads."""
import pytest
from click.testing import CliRunner

from phoonnx_train.preprocess import cli

# Each set is also wrong for --num-langs or --lang-id-map, which is a usage error (exit 2).
LANGUAGE_ERRORS = [
    ["--num-langs", "2"],
    ["--lang-id-map", "pt=0"],
    ["--lang-id-map", "en=0", "--language-id", "9"],
    ["--lang-id-map", "en=3", "--num-langs", "1"],
]


@pytest.mark.parametrize("language_options", LANGUAGE_ERRORS, ids=" ".join)
def test_both_speaker_options_are_refused_before_the_language_options(tmp_path, language_options):
    result = CliRunner().invoke(cli, [
        "--input-dir", str(tmp_path), "--output-dir", str(tmp_path / "out"), "--language", "en-US",
        "--phoneme-type", "graphemes", "--max-workers", "1",
        "--single-speaker", "--speaker-id", "0", *language_options])
    assert result.exit_code == 1, result.output
    assert "Aborted!" in result.output and "Usage:" not in result.output


@pytest.mark.parametrize("language_options", LANGUAGE_ERRORS, ids=" ".join)
def test_a_wrong_language_option_alone_is_a_usage_error(tmp_path, language_options):
    result = CliRunner().invoke(cli, [
        "--input-dir", str(tmp_path), "--output-dir", str(tmp_path / "out"), "--language", "en-US",
        "--phoneme-type", "graphemes", "--max-workers", "1", "--single-speaker", *language_options])
    assert result.exit_code == 2, result.output
    assert "Usage:" in result.output
