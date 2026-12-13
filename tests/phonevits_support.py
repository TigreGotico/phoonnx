"""Shared fixtures of the PhoneVITS tests: a tiny corpus, a tiny model and a tiny VITS teacher.

Every model is random, and runs on the CPU in seconds.
"""
import json
from pathlib import Path

import torch

from phoonnx_train.engines.base import TrainingEngineConfig
from phoonnx_train.phonevits.lightning import PhoneVitsModel
from phoonnx_train.phonevits.sampler import ModalitySampler, PhoneVitsCollate
from phoonnx_train.phonevits.units import SPECIAL_IDS, feature_names, phonematcher_version, segment_vector
from phoonnx_train.vits.dataset import UtteranceTensors

# the segments of the corpus, then a nasal a (a base and a mark in the VITS voice), the two letters g
# (one vector each in phonematcher), and a segment that the VITS voice does not have
INVENTORY = ["a", "b", "k", "o", "t", "\u00e3", "g", "\u0261", "\u0283"]
GRAPHEME_MAP = {"a": 13, "b": 14, "c": 15, "o": 16, "t": 17}
NUM_SYMBOLS = 18
NAMES = feature_names()
SEGMENT_FEATURES = [segment_vector(s, NAMES) for s in INVENTORY]
# (text, phone words): the phone words spell the text
SENTENCES = [("a cat", ["a", "kat"]), ("to bat", ["to", "bat"]),
             ("cab", ["kab"]), ("a cot a bat", ["a", "kot", "a", "bat"])]
HOP = 16
TINY = dict(
    inter_channels=16, hidden_channels=16, filter_channels=32, n_heads=1, n_layers=1,
    p_dropout=0.0, resblock="2", resblock_kernel_sizes=(3,), resblock_dilation_sizes=((1, 2),),
    upsample_rates=(4, 4), upsample_initial_channel=16, upsample_kernel_sizes=(8, 8),
    filter_length=64, win_length=64, hop_length=HOP, mel_channels=16, sample_rate=16000,
    segment_size=HOP * 8, use_sdp=False,
)
# the VITS voice of the teacher and the warm start: its own ids and its own tokenization,
# with the pad id between symbols. It writes the nasal a as a base and a mark.
TEACHER_MAP = {"_": 0, "^": 1, "$": 2, " ": 3, "t": 4, "o": 5, "k": 6, "b": 7, "a": 8, "\u0303": 9,
               "g": 10, "\u0261": 11, "\u02c8": 12}


def config_fields():
    return {"special_ids": SPECIAL_IDS, "grapheme_id_map": GRAPHEME_MAP, "feature_names": NAMES,
            "phonematcher_version": phonematcher_version(), "ctc_segments": INVENTORY,
            "segment_features": SEGMENT_FEATURES}


def teacher_ids(text_words):
    """The row in the tokenization of the VITS voice: BOS, then each symbol after a pad, then pad and EOS."""
    symbols = list(" ".join(text_words))
    ids = [TEACHER_MAP["^"]]
    for symbol in symbols:
        ids += [0, TEACHER_MAP[symbol]]
    return ids + [0, TEACHER_MAP["$"]]


def encode(text, phone_words):
    """text_ids, phone_ids, segment_index and word_spans in the layout of preprocess --phonevits."""
    text_ids = [1] + [3 if c == " " else GRAPHEME_MAP[c] for c in text] + [2]
    phone_ids, segments, spans = [1], [-1], []
    starts = [i + 1 for i, c in enumerate(text) if c != " " and (i == 0 or text[i - 1] == " ")]
    for index, word in enumerate(phone_words):
        if index:
            phone_ids.append(3)
            segments.append(-1)
        start = len(phone_ids)
        phone_ids += [4] * len(word)
        segments += [INVENTORY.index(c) for c in word]
        end = text.find(" ", starts[index])
        spans.append({"text": [starts[index], len(text) + 1 if end < 0 else end + 1],
                      "phone": [start, len(phone_ids)]})
    return text_ids, phone_ids + [2], segments + [-1], spans


def utterance(text, phone_words, frames=24, spans=True, teacher=False):
    text_ids, phone_ids, segments, word_spans = encode(text, phone_words)
    gen = torch.Generator().manual_seed(len(text))
    return UtteranceTensors(
        phoneme_ids=torch.LongTensor(phone_ids),
        spectrogram=torch.rand(TINY["filter_length"] // 2 + 1, frames, generator=gen),
        audio_norm=torch.rand(1, frames * HOP, generator=gen) * 2 - 1,
        text_ids=torch.LongTensor(text_ids), phone_ids=torch.LongTensor(phone_ids),
        segment_index=torch.LongTensor(segments), word_spans=word_spans if spans else None,
        teacher_ids=torch.LongTensor(teacher_ids(phone_words)) if teacher else None,
    )


def build_model(**overrides):
    torch.manual_seed(0)
    kwargs = dict(TINY, num_symbols=NUM_SYMBOLS, num_speakers=1, **config_fields_for_model())
    kwargs.update(overrides)
    return PhoneVitsModel(**kwargs)


def config_fields_for_model():
    fields = config_fields()
    del fields["special_ids"], fields["phonematcher_version"]
    return fields


def collate(modality_probs, seed=0, teacher=False):
    sampler = ModalitySampler(modality_probs, generator=torch.Generator().manual_seed(seed))
    return PhoneVitsCollate(sampler, is_multispeaker=False, segment_size=TINY["segment_size"])


def batch_in_mode(mode, teacher=False):
    probs = [0.0, 0.0, 0.0]
    probs[mode] = 1.0
    return collate(probs)([utterance(t, p, teacher=teacher) for t, p in SENTENCES])


def write_dataset(path: Path, lang_ids=None, num_langs=None, phonevits=True, teacher=False):
    """The four sentences as a dataset with a different number of frames each, so the batch order is known."""
    rows = []
    for index, (text, words) in enumerate(SENTENCES):
        utt = utterance(text, words, frames=24 + 4 * index, teacher=teacher)
        torch.save(utt.audio_norm, path / f"norm{index}.pt")
        torch.save(utt.spectrogram, path / f"spec{index}.pt")
        row = {"phoneme_ids": utt.phoneme_ids.tolist(), "audio_norm_path": str(path / f"norm{index}.pt"),
               "audio_spec_path": str(path / f"spec{index}.pt"), "text": text}
        if phonevits:
            row.update(text_ids=utt.text_ids.tolist(), phone_ids=utt.phone_ids.tolist(),
                       segment_index=utt.segment_index.tolist(), word_spans=utt.word_spans)
        if teacher:
            row["teacher_ids"] = utt.teacher_ids.tolist()
        if lang_ids is not None:
            row["language_id"] = lang_ids[index]
        rows.append(json.dumps(row))
    (path / "dataset.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    if num_langs:
        (path / "config.json").write_text(json.dumps({"num_langs": num_langs}), encoding="utf-8")


def engine_config(**extra):
    return TrainingEngineConfig(num_symbols=NUM_SYMBOLS, num_speakers=1, sample_rate=16000, extra=dict(
        {k: v for k, v in TINY.items() if k != "sample_rate"}, **config_fields(),
        batch_size=4, validation_split=0.0, num_test_examples=0, num_workers=0, **extra))


def make_teacher(tmp_path, **hparams):
    """A random plain VITS checkpoint with its own ids, and the config.json that names them."""
    from phoonnx_train.vits.lightning import VitsModel

    torch.manual_seed(5)
    teacher = VitsModel(num_symbols=len(TEACHER_MAP), num_speakers=1, dataset=None, **TINY, **hparams).eval()
    ckpt = tmp_path / "teacher.ckpt"
    torch.save({"state_dict": teacher.state_dict(), "hyper_parameters": dict(teacher.hparams)}, ckpt)
    config = tmp_path / "teacher.json"
    config.write_text(json.dumps({"phoneme_id_map": {s: [i] for s, i in TEACHER_MAP.items()}}))
    return teacher, ckpt, config
