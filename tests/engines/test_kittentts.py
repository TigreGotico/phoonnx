"""Tests for KittenTTS voices routed through the existing StyleTTS2 adapter.

KittenTTS (KittenML/kitten-tts-{nano-0.1,nano-0.2,mini-0.1}) uses the exact
StyleTTS2Adapter single-graph contract (input_ids + style[1,256] + speed ->
waveform @ 24kHz) already implemented for StyleTTS2/Kokoro, so no new adapter
class or ``detect()`` extension is needed -- these tests pin that down and
guard the vocab/index against regressions.
"""
import ast
import inspect
import json
import re
import textwrap
from pathlib import Path

import numpy as np
import pytest

from phoonnx.engines import get_adapter, detect_engine
from phoonnx.engines.styletts2 import StyleTTS2Adapter
from phoonnx.engines.base import AdapterSynthesisRequest
from phoonnx.config import VoiceConfig
from phoonnx.formats import LoadRequest, PhoonnxLoader

VOICE_INDEX = json.loads(
    (Path(__file__).parent.parent.parent / "phoonnx" / "voice_index" / "styletts2.json").read_text()
)

kittentts = pytest.importorskip("kittentts")


def _upstream_kittentts_symbols() -> str:
    """Statically pull the literal symbol string out of the REAL, installed
    kittentts==0.1.3 package's ``KittenTTS.__init__`` via ``ast`` -- no
    instantiation (which would call ``hf_hub_download`` over the network),
    just source inspection. This is the independent corroboration: it does
    not read back anything from export_kittentts.py or duplicate a
    hand-copied literal, it recomputes the ground truth from upstream
    itself so a bad transcription fails loudly here.
    """
    src = textwrap.dedent(inspect.getsource(kittentts.KittenTTS.__init__))
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "enumerate"
        ):
            arg = node.args[0]
            if (
                isinstance(arg, ast.Call)
                and isinstance(arg.func, ast.Name)
                and arg.func.id == "list"
                and isinstance(arg.args[0], ast.Constant)
            ):
                return arg.args[0].value
    raise AssertionError(
        "could not find the TextCleaner symbol literal in kittentts.KittenTTS.__init__ "
        "-- upstream source shape changed, re-verify the export script by hand"
    )


_KITTENTTS_SYMBOLS = _upstream_kittentts_symbols()


def test_upstream_kittentts_symbols_match_embedded_literal():
    """Genuine independent corroboration: diff the REAL upstream
    kittentts==0.1.3 TextCleaner symbol literal (extracted via ast from the
    installed package, not retyped) against export_kittentts.py's embedded
    copy. Fails loudly if the "verbatim, copied not retyped" transcription
    was ever wrong."""
    import importlib.util
    script_path = (Path(__file__).parent.parent.parent / "scripts" / "conversion"
                    / "styletts2" / "export_kittentts.py")
    spec = importlib.util.spec_from_file_location("export_kittentts", script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert _KITTENTTS_SYMBOLS == mod._KITTENTTS_SYMBOLS


def _req(n=5, **p):
    return AdapterSynthesisRequest(phoneme_ids=np.arange(1, n + 1, dtype=np.int64)[None, :],
                                    phoneme_lengths=np.array([n], np.int64), params=p)


def _kittentts_entries():
    return {vid: v for vid, v in VOICE_INDEX.items() if vid.startswith("kittentts/")}


# --- engine routing / detect: no new adapter, no detect() change needed ----

def test_kittentts_uses_existing_styletts2_engine_string():
    """engine=='styletts2' must already resolve to StyleTTS2Adapter (Kokoro's
    detect() path), so KittenTTS needs zero adapter/detect() changes."""
    assert isinstance(get_adapter("styletts2"), StyleTTS2Adapter)
    assert StyleTTS2Adapter.detect(config={"engine": "styletts2"}) is True
    assert isinstance(detect_engine(config={"engine": "styletts2"}), StyleTTS2Adapter)


# --- vocab correctness: every TextCleaner symbol is tokenizable -----------

def test_every_kittentts_symbol_is_tokenizable():
    """The config's phoneme_id_map must cover every symbol KittenTTS's own
    TextCleaner can emit -- built programmatically from the same literal, not
    hand-copied, so this is correct-by-construction rather than a fixture."""
    expected_map = {s: i for i, s in enumerate(list(_KITTENTTS_SYMBOLS))}
    entries = _kittentts_entries()
    assert entries, "no kittentts/* entries found in styletts2.json"

    # config.json is not shipped locally (it lives on the HF mirror); rebuild
    # it the same way export_kittentts.py does and check parity here so a
    # vocab regression is caught without a network fetch.
    import importlib.util
    script_path = (Path(__file__).parent.parent.parent / "scripts" / "conversion"
                    / "styletts2" / "export_kittentts.py")
    spec = importlib.util.spec_from_file_location("export_kittentts", script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    built_map = mod.build_phoneme_id_map()

    assert built_map == expected_map
    # ids stay within the embedding table range built by the same enumerate();
    # note upstream's literal has duplicate quote glyphs, so a few earlier ids
    # get silently overwritten by later duplicates (dict-comprehension quirk
    # from kittentts==0.1.3 itself) -- ids are valid but not contiguous.
    assert max(built_map.values()) < len(list(_KITTENTTS_SYMBOLS))
    assert min(built_map.values()) == 0


def test_kittentts_vocab_ids_line_up_with_embedding_table_size():
    import importlib.util
    script_path = (Path(__file__).parent.parent.parent / "scripts" / "conversion"
                    / "styletts2" / "export_kittentts.py")
    spec = importlib.util.spec_from_file_location("export_kittentts", script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for tier in mod.TIERS:
        cfg = mod.build_config(tier)
        # the token embedding of every Kitten graph has 178 rows; the map has 175 keys
        assert cfg["num_symbols"] == 178
        assert max(cfg["phoneme_id_map"].values()) < cfg["num_symbols"]
        assert cfg["engine"] == "styletts2"
        assert cfg["phoneme_type"] == "espeak"
        assert cfg["alphabet"] == "ipa"


# --- config routing: canonical phoonnx config is recognised ----------------

def test_kittentts_config_is_canonical_phoonnx_shape():
    import importlib.util
    script_path = (Path(__file__).parent.parent.parent / "scripts" / "conversion"
                    / "styletts2" / "export_kittentts.py")
    spec = importlib.util.spec_from_file_location("export_kittentts", script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg_dict = mod.build_config("nano-0.1")
    assert PhoonnxLoader.detect(LoadRequest(config=cfg_dict))
    cfg = VoiceConfig.from_dict(cfg_dict)
    assert cfg.engine.value == "styletts2"
    assert cfg.sample_rate == 24000


# --- voice index well-formedness -------------------------------------------

def test_kittentts_voice_index_well_formed():
    entries = _kittentts_entries()
    assert len(entries) == 24, "expected 3 tiers x 8 voices"
    tiers = {"nano-0.1", "nano-0.2", "mini-0.1"}
    seen_tiers = set()
    for vid, entry in entries.items():
        assert entry["voice_id"] == vid
        assert entry["engine"] == "styletts2"
        assert entry["phoneme_type"] == "espeak"
        assert entry["alphabet"] == "ipa"
        assert entry["lang"] == "en-US"
        assert re.match(r"https://huggingface\.co/OpenVoiceOS-Model-Exports/styletts2-en_us-kitten-[^/]+/resolve/[0-9a-f]{40}/", entry["model_url"])
        assert re.match(r"https://huggingface\.co/OpenVoiceOS-Model-Exports/styletts2-en_us-kitten-[^/]+/resolve/[0-9a-f]{40}/", entry["config_url"])
        assert entry["style_url"] and entry["style_url"].endswith(".bin")
        tier = vid.split("/", 1)[1].rsplit("-expr-voice", 1)[0]
        for t in tiers:
            if vid.startswith(f"kittentts/{t}-"):
                seen_tiers.add(t)
    assert seen_tiers == tiers


def test_kittentts_voice_index_ids_unique():
    entries = _kittentts_entries()
    assert len(entries) == len(set(entries))
