"""VoiceConfig.from_dict(...).to_dict() of every fixture config equals the stored output.

Regenerate with ``python -m tests.runtime.test_config_to_dict_golden > tests/fixtures/config_to_dict.json``
when a change is meant to alter what a config loads into.
"""
import copy
import json
from pathlib import Path

from phoonnx.config import VoiceConfig
from tests.config_fixtures import CANONICAL, COQUI, PIPER, TRANSFORMERS, VOSK

FIXTURES = Path(__file__).parent.parent / "fixtures"
GOLDEN = FIXTURES / "config_to_dict.json"


def _read(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def cases():
    """Each fixture config by name, with the keyword arguments of its ``from_dict`` call."""
    out = {"PIPER": (PIPER, {}), "VOSK": (VOSK, {}), "COQUI": (COQUI, {}), "CANONICAL": (CANONICAL, {}),
           "TRANSFORMERS": ({"sampling_rate": 16000}, TRANSFORMERS)}
    for path in sorted((FIXTURES / "index_text_facts").glob("*.json")):
        out[f"index_text_facts/{path.name}"] = (_read(f"index_text_facts/{path.name}"), {})
    for name in ("miro_sv-SE.piper.json", "tiny_vanya_m1.json", "tinyvoca_config.json"):
        out[name] = (_read(name), {})
    out["mimic3_en_us_vctk_low.json"] = (_read("mimic3_en_us_vctk_low.json")["config"], {})
    for kind, entry in _read("piper_phoneme_types.json").items():
        if kind != "source":
            out[f"piper_phoneme_types.json/{kind}"] = (entry["config"], {})
    for voice, entry in _read("id_parity.json")["voices"].items():
        out[f"id_parity.json/{voice}"] = (entry["files"]["config_url"], {})
    return out


def plain(native):
    """*native* as parsed JSON, without the package version that each release changes."""
    return json.loads(json.dumps({**native, "phoonnx_version": None}, default=str))


def snapshot():
    return {name: plain(VoiceConfig.from_dict(copy.deepcopy(config), **copy.deepcopy(options)).to_dict())
            for name, (config, options) in cases().items()}


def test_to_dict_equals_the_stored_output():
    stored = json.loads(GOLDEN.read_text(encoding="utf-8"))
    current = snapshot()
    assert sorted(current) == sorted(stored)
    for name, native in stored.items():
        assert current[name] == native, name


if __name__ == "__main__":
    print(json.dumps(snapshot(), ensure_ascii=False, indent=1, sort_keys=True))
