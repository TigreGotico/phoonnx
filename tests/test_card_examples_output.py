"""The sha256 of the text that card_examples writes for each engine, from fixed inputs and no network."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import card_examples  # noqa: E402

# one voice index entry for each engine whose example reads the entry
ENTRIES = json.loads((Path(__file__).parent / "data" / "card_examples_entries.json").read_text("utf-8"))

IDS = {symbol: [n] for n, symbol in enumerate("_^$ abcdefghijklmnopqrstuvwxyzáéêíóôãõç.,?!")}
PIPER = {"piper_version": "1.0.0", "phoneme_type": "espeak", "audio": {"sample_rate": 22050},
         "espeak": {"voice": "en-us"}, "num_speakers": 2, "speaker_id_map": {"amy": 0, "joe": 1},
         "phoneme_id_map": IDS}
NATIVE = {"phoonnx_version": "1.0", "engine": "phoonnx", "phoneme_type": "espeak", "alphabet": "ipa",
          "lang_code": "en-us", "audio": {"sample_rate": 22050},
          "phoneme_id_map": {**{s: i[0] for s, i in IDS.items()}, "aɪ": 60}}
PT = {**NATIVE, "phoneme_type": "graphemes", "alphabet": "unicode", "lang_code": "pt-PT"}
VITS = {"inputs": {"input": 2, "input_lengths": 1, "scales": 1, "sid": 1}}


def vocoder(kind, **config):
    return {"file": f"voc/{kind}.onnx", "type": kind, "inputs": {"mel": 3}, "config": config}


# the voice config and the files of one voice for each engine whose example reads the config
CONFIGS = {
    "piper": (PIPER, VITS),
    "piper-arabic": ({**PIPER, "espeak": {"voice": "ar"}}, VITS),
    "coqui": ({**NATIVE, "engine": "coqui"}, {"inputs": {"x": 2, "x_length": 1, "noise_scale": 1,
                                                          "length_scale": 1, "noise_scale_w": 1}}),
    "phoonnx": (PT, VITS),
    "transformers": ({**NATIVE, "engine": "transformers"},
                     {"inputs": {"input_ids": 2, "attention_mask": 2}}),
    "shami": ({**NATIVE, "engine": "shami", "phoneme_type": "shami", "lang_code": "apc"},
              {"inputs": {"phoneme_ids": 2, "phoneme_lengths": 1, "language_ids": 2, "speaker_id": 1}}),
    "optispeech": ({**NATIVE, "engine": "optispeech"},
                   {"inputs": {"x": 2, "x_lengths": 1, "scales": 1, "sids": 1, "lids": 1}}),
    "styletts2": ({**NATIVE, "engine": "styletts2"},
                  {"inputs": {"input_ids": 2, "attention_mask": 2, "style": 2, "speed": 1},
                   "style": {"file": "style.bin"}}),
    "glowtts": ({**NATIVE, "engine": "glowtts"},
                {"inputs": {"input": 2, "input_lengths": 1, "scales": 1, "sid": 1},
                 "vocoder": vocoder("hifigan")}),
    "matcha": ({**NATIVE, "engine": "matcha"},
               {"inputs": {"x": 2, "x_lengths": 1, "scales": 1, "spks": 1}, "outputs": ["mel", "mel_lengths"],
                "vocoder": vocoder("vocos")}),
    "matcha-embedded": ({**NATIVE, "engine": "matcha"},
                        {"inputs": {"x": 2, "x_lengths": 1, "scales": 1}, "outputs": ["wav", "wav_lengths"]}),
    "matcha-signal": ({**NATIVE, "engine": "matcha"},
                      {"inputs": {"x": 2, "x_lengths": 1, "scales": 1}, "outputs": ["wav", "mel_lengths"]}),
    "mixertts": ({**NATIVE, "engine": "mixertts"},
                 {"inputs": {"token_ids": 2, "pace": 1, "speaker": 1, "emotion": 1, "pitch_mul": 2, "pitch_add": 2},
                  "vocoder": vocoder("hifigan", stats_norm=True, mel_mean=[0.0])}),
    "fastpitch": ({**NATIVE, "engine": "fastpitch"},
                  {"inputs": {"token_ids": 2, "pace": 1}, "vocoder": vocoder("vocos")}),
    "vits_prior_split": (NATIVE, {"model": "duration.onnx", "decode": "decode.onnx"}),
    "vosk": ({**NATIVE, "engine": "vosk"}, VITS),
}

SHA256 = {
    "arktts": "2a593d42b588a7d7d46c72388d815d202d747616f44cdf41b25fc56c9bf69847",
    "chatterbox-base": "67bb3050d4e1ff124fc1ac9788704b8c5b3c52b3a71b89f2243b9e26f24f588b",
    "chatterbox-multilingual": "284d0c9f8312a06eb9ed551fec22b7027ab9f98d063948909b19140585c26b77",
    "chatterbox-turbo": "e6e9f18e3c728e468819e07f98f082d1860dedcef6b097b3e48da0bafa6929b2",
    "f5tts-char": "561712dcd9db1389c1616ecd9ca25cb967467af5f1948761bcdf6f2ccb92ac55",
    "f5tts-pinyin": "4f8c4d2346ddb008c058563695f6e417c75386c3a8675cc09a789a5a193d2424",
    "indic_parler": "cc0d8a8c9c8365e2fecf5b0921827ad021a0830845162368c896e2b71244711f",
    "llasa": "7b6f232729351cd8ca7a7ef4ecc875ff3479be46145a31a98955dd1f7b07cde8",
    "magpie-ar": "1d0105a781d29bcb61e596b1805d86cb127d6cd8bb115d7a004d27790f3cf3d4",
    "magpie-en": "217bec95cddfd4b04522d7db65e225331cabcca2b3beeae07765f40c64ce306f",
    "magpie-fr": "5bdcfdb2bdba1ed4824c051cab74c176edf39e546aa101f6b4dab80ca5cff67d",
    "magpie-it": "2b67679a5b257e739d958e33cb95ed507d2a1103759de2b3fc83afed21b6d656",
    "magpie-ko": "b419996e931a5328fa0737a313e959830198dc4c575e530393c2f1ed36618852",
    "magpie-vi": "b4008441c01da0d3c99b5415605e3d4e7d5ee256c7e94ae10c40732a359f0663",
    "mosstts": "81d59ca7bb6f2331f067a645b1b7959950947bc8c9742e9b139538825bce9972",
    "neutts": "dab336ed2b1ae1f101b5d67c1d0ce63cccbd025eb129696081fae9064f96a526",
    "omnivoice": "d5f85bd59d2cf4e0020a85fba46181fa28d135fe3ec0e37e9ae55448dd70d901",
    "orpheus": "3b61a9fa4a4400284dfcc984f3b816979181d35fdd5a59a0fddd23b60a391beb",
    "outetts": "fe0c9b27ed3f8b64704c371fc943103f4db66df0512f1204e47832753eb29c57",
    "pockettts": "60adc3da622edb7f88bed48c0699e1f715fed81df8ac46f7f65ae2958e93240d",
    "qwen3tts": "6383fee98f7f11075019f6f5c4f66db7e5f07aeaa115e1036d95231dbed0e239",
    "rapido": "ffb561b5032afc729747eab492f1cde0d4ee4626148cea134dd4e02869403b77",
    "sparktts": "680aa35ffcef07ee6e8c1c345753c86065b416ea6bd4760bb8748248e685ad41",
    "supertonic": "09589f1dbc93d321e43be1c1015c31e2548a3496685d3205e6f00aad51d2bb13",
    "piper": "8a4ac50ca222a0dd83123f7090d12ecb73e0f85371a22533c5798efb2c82eb76",
    "piper-arabic": "fcdd22814fd1656d1a1ece4f6b4937f9207f6f23e1c909944e16fbcf315082ea",
    "coqui": "7deee04da08a05007da041219a83190cff224c3f8e77e443e8544fd641e1b019",
    "phoonnx": "6c902e984137638d4afffdd74f85e47c04f717aa1155f23537cdfda87d160114",
    "transformers": "4591ba5de47601750573396c0bca074e99f5f92c8a465c114edb44fe8be6e917",
    "shami": "8b8ffea54c8f00cb58147769e3418e1c97a71cc5bcc0ee135fb37e2619172f0a",
    "optispeech": "76b75442b30b7bbdbed4469e70b7c41709c19c1a7c84567a9a6c1f88f56f6ba8",
    "styletts2": "a5aa1c6541ee71cda2cd6f26f689bf5ea036b0fe2267b6a41e88014c1f8cf7fb",
    "glowtts": "2684b549d52258e35ac78793ff9f6bc971be9275a02bdcc03a82284104d9254e",
    "matcha": "909b356e2e0a661b666303fa493c7a278a34e869a12ce545f31bb3d387d344af",
    "matcha-embedded": "d06e2528de920e2484fec14680586fe73609848f9ce29ef06e3608de36c1ff93",
    "matcha-signal": "c569ac2b33ec8eaa36b7debd22da9e3b79bb00048364305581e6785c6dfc0fd7",
    "mixertts": "4e78b36d61b55bad4a0092e6a570ad16ac0d9284583358760e763a680f9f43ff",
    "fastpitch": "d2b7717f2954dd8993fb377822dcb5bfb119c0e2bbae6c9388c96a42ba932e0b",
    "vits_prior_split": "1a2a268c7fb7a10bddad0450632cef52f271a0e02457cce8f49791143b949405",
    "vosk": "ff3ad0aaf1d662c4258a2d1e30ef90f55cf046bfd3048e2c0f72f23470ca81b4",
}


def written(function, *args, **kwargs) -> str:
    try:
        return function(*args, **kwargs)
    except card_examples.UnsupportedExample as error:
        return f"UnsupportedExample: {error}"


def card_text(case: str) -> str:
    """Everything card_examples writes for *case*: the example, and the text with and without phoonnx."""
    if case in ENTRIES:
        config = ENTRIES[case]
        files = card_examples.index_files(config)
        repo_id = files["model"]["repo"]
    else:
        config, files = CONFIGS[case]
        repo_id = "Phoonnx/voice"
    return "\n=====\n".join([
        written(card_examples.standalone_example, config, files, repo_id=repo_id, text="Hello there."),
        written(card_examples.standalone_example, config, files, repo_id=repo_id),
        written(card_examples.without_phoonnx, config),
        written(card_examples.with_phoonnx, config),
    ])


def test_each_engine_has_a_case():
    cases = set(ENTRIES) | set(CONFIGS)
    assert set(card_examples.INDEX_TEMPLATES) == {case.split("-")[0] for case in ENTRIES}
    assert cases == set(SHA256)


@pytest.mark.parametrize("case", [*ENTRIES, *CONFIGS])
def test_the_written_text(case):
    assert hashlib.sha256(card_text(case).encode()).hexdigest() == SHA256[case]
