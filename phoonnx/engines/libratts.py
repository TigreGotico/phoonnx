"""Libra-TTS inference adapter: a distilled Qwen3-TTS talker on the upstream ONNX graphs.

Libra-TTS (Ekam, Apache-2.0, ``ekambrar100/Libra-TTS``, weights ``Ekam/Libra-TTS``) is
distilled from Qwen3-TTS-12Hz-1.7B-CustomVoice. It keeps the Qwen3-TTS layout: a talker
writes code group 0 of each 80 ms frame, a residual predictor writes groups 1-15, and the
Qwen3-TTS 12.5 Hz codec decoder turns the codes into 24 kHz audio. It has 8 voices and 16
languages, and reads written text as it is.

The adapter loads the three published graphs unchanged::

    talker.onnx     prompt ids or one frame of codes + KV cache -> hidden, code-0 logits
    predictor.onnx  one residual-predictor position -> logits of the next code group
    decoder.onnx    up to 8 frames of codes + causal state -> waveform and the next state

plus ``config.json``, ``tokenizer.json`` (Qwen2 BPE) and the ``frontend/`` files of the
model repo. The talker is the voice's ``session``; the other graphs and files come from
``engine_params``.

Sampling follows ``libra_tts/sampling.py``: top-k and temperature, then a Gumbel draw
whose noise is a counter hash of (seed, frame, code group, token). A seed therefore gives
the same codes as the upstream ONNX, MLX and CUDA backends.
"""
import json
import re
import unicodedata
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import onnxruntime

from phoonnx.engines.base import AdapterSynthesisRequest, AdapterSynthesisResult, BaseOnnxAdapter, graph_inputs
from phoonnx.providers import make_session
from phoonnx.tokenizer import BPETokenizer
from phoonnx.util import LOG

DECODE_CHUNK = 8
"""Frames per decoder call. The decoder carries its causal state, so any chunk size gives
the audio of one pass (``onnx_backend.py:17``)."""

MAX_SECONDS = 20.0
"""Longest utterance, in seconds of estimated speech (``frontend.py:25``)."""

DEFAULT_SAMPLING = {"temperature": 0.5, "top_k": 50, "repetition_penalty": 1.05,
                    "min_new_frames": 2, "sub_temperature": 0.5, "sub_top_k": 50}
"""``Sampling`` in ``libra_tts/config.py``; ``config.json`` holds the same values."""


# ----------------------------------------------------------------------------- sampling
K_SEED, K_STEP, K_GROUP, K_TOK = 0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D, 0x27D4EB2F
M32 = 0xFFFFFFFF


def _fmix32(h: np.ndarray) -> np.ndarray:
    h = h ^ (h >> np.uint32(16))
    h = h * np.uint32(0x85EBCA6B)
    h = h ^ (h >> np.uint32(13))
    h = h * np.uint32(0xC2B2AE35)
    return h ^ (h >> np.uint32(16))


def hash_uniform(seed: int, frame: int, group: int, n_tok: int) -> np.ndarray:
    """Uniform (0, 1) float32 noise of one draw, one value per token (``sampling.py:19``)."""
    with np.errstate(over="ignore"):
        h = np.array([(seed * K_SEED + frame * K_STEP + group * K_GROUP) & M32], np.uint32)
        h = _fmix32(h)
        h = _fmix32(h ^ (np.arange(n_tok, dtype=np.uint32) * np.uint32(K_TOK)))
        h = _fmix32(h + np.uint32(0x6A09E667))
    return ((h >> np.uint32(8)).astype(np.float32) + 0.5) / float(1 << 24)


def top_k_mask(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 0 or k >= x.shape[-1]:
        return x
    kth = np.partition(x, -k)[-k]
    return np.where(x < kth, -np.inf, x)


def sample(x: np.ndarray, seed: int, frame: int, group: int) -> int:
    """The Gumbel-max draw over processed logits *x*."""
    u = hash_uniform(seed, frame, group, x.shape[-1])
    with np.errstate(divide="ignore", invalid="ignore"):
        y = x - np.log(-np.log(u))
    # a masked token whose noise is u == 1 gives NaN, and NaN must never win
    return int(np.argmax(np.where(np.isnan(y), -np.inf, y)))


def first_code(logits: np.ndarray, seen: np.ndarray, frame: int, s: Dict[str, Any], eos: int,
               suppressed: Tuple[int, int]) -> np.ndarray:
    """Code-0 logits after the repetition penalty, the minimum length, the suppressed control
    ids, temperature and top-k, in that order (``sampling.py:43``)."""
    x = logits.astype(np.float32)
    penalty = s["repetition_penalty"]
    if penalty != 1.0:
        x = np.where(seen, np.where(x < 0, x * penalty, x / penalty), x)
    keep = x[eos] if frame >= s["min_new_frames"] else -np.inf
    lo, hi = suppressed
    x[lo:hi] = -np.inf
    x[eos] = keep
    return top_k_mask(x / s["temperature"], int(s["top_k"]))


def residual_code(logits: np.ndarray, s: Dict[str, Any]) -> np.ndarray:
    return top_k_mask(logits.astype(np.float32) / s["sub_temperature"], int(s["sub_top_k"]))


def utterance_seed(seed: int, index: int) -> int:
    """The seed of the *index*-th utterance of one call (``api.py:114``)."""
    return (seed * 1000003 + 7919 * index) & 0x7FFFFFFF


# ----------------------------------------------------------------------------- prompt
def build_prompt(cfg: Dict[str, Any], ids: Sequence[int], voice_id: int, lang_id: int,
                 style_ids: Optional[Sequence[int]] = None) -> Dict[str, np.ndarray]:
    """The two-channel prompt of one utterance, as the talker's four prompt inputs.

    *ids* are the ids of ``<|im_start|>assistant\\n{text}<|im_end|>\\n<|im_start|>assistant\\n``.
    Positions, as ``prompt.py`` builds them:

    1. the optional style ids and the three role ids, text channel only;
    2. six control positions: text ``pad x5, bos``, codec ``think, think_bos, language,
       think_eos, voice, pad``;
    3. the text ids and ``tts_eos``, against codec ``pad``;
    4. text ``pad`` against codec ``bos``, where the audio starts.
    """
    tokens, codec = cfg["tokens"], cfg["codec_ids"]
    a = list(ids)
    if a[0] != tokens["im_start"] or a[-5] != tokens["im_end"]:
        raise ValueError("Libra-TTS prompt ids do not follow the chat template")
    role, text = list(style_ids or []) + a[:3], a[3:-5]
    codec_ctrl = [codec["think"], codec["think_bos"], lang_id, codec["think_eos"], voice_id, codec["pad"]]
    text_ctrl = [tokens["tts_pad"]] * (len(codec_ctrl) - 1) + [tokens["tts_bos"]]
    text_ids = role + text_ctrl + text + [tokens["tts_eos"], tokens["tts_pad"]]
    codec_ids = [0] * len(role) + codec_ctrl + [codec["pad"]] * (len(text) + 1) + [codec["bos"]]
    codec_mask = [0.0] * len(role) + [1.0] * (len(codec_ids) - len(role))
    return {"text_ids": np.array([text_ids], np.int64),
            "text_mask": np.ones((1, len(text_ids)), np.float32),
            "codec_ids": np.array([codec_ids], np.int64),
            "codec_mask": np.array([codec_mask], np.float32)}


def style_text(cfg: Dict[str, Any], style: Optional[str], pace: Optional[str] = None) -> Optional[str]:
    """The instruction the model was trained on for *style* and *pace* (``config.py:58``)."""
    if not style:
        if pace:
            raise ValueError("Libra-TTS pace needs a style, e.g. style='calm', pace='slow'")
        return None
    styles, paces = cfg.get("styles", {}), cfg.get("paces", {})
    s = style.strip().lower()
    if s in styles:
        s = styles[s][0]
    elif not any(s in phrasings for phrasings in styles.values()):
        raise ValueError(f"Libra-TTS has no style {style!r}; one of {', '.join(styles)}")
    if pace:
        if pace not in paces:
            raise ValueError(f"Libra-TTS has no pace {pace!r}; one of {', '.join(paces)}")
        s += ", " + paces[pace]
    return s


# ----------------------------------------------------------------------------- English
ARPA_IPA = {"AA": "ɑ", "AE": "æ", "AH": "ʌ", "AO": "ɔ", "AW": "aʊ", "AY": "aɪ", "EH": "ɛ", "ER": "ɜɹ", "EY": "eɪ",
            "IH": "ɪ", "IY": "i", "OW": "oʊ", "OY": "ɔɪ", "UH": "ʊ", "UW": "u",
            "B": "b", "CH": "tʃ", "D": "d", "DH": "ð", "F": "f", "G": "g", "HH": "h", "JH": "dʒ", "K": "k", "L": "l",
            "M": "m", "N": "n", "NG": "ŋ", "P": "p", "R": "ɹ", "S": "s", "SH": "ʃ", "T": "t", "TH": "θ", "V": "v",
            "W": "w", "Y": "j", "Z": "z", "ZH": "ʒ"}
UNSTRESSED = {"AH": "ə", "ER": "əɹ"}
STRESS = {"1": "ˈ", "2": "ˌ", "0": ""}
VOWELS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}
LETTER_ARPA = {"A": "EY", "B": "B IY", "C": "S IY", "D": "D IY", "E": "IY", "F": "EH F", "G": "JH IY", "H": "EY CH",
               "I": "AY", "J": "JH EY", "K": "K EY", "L": "EH L", "M": "EH M", "N": "EH N", "O": "OW", "P": "P IY",
               "Q": "K Y UW", "R": "AA R", "S": "EH S", "T": "T IY", "U": "Y UW", "V": "V IY", "W": "D AH B AH L Y UW",
               "X": "EH K S", "Y": "W AY", "Z": "Z IY"}
LEX_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")
LEX_GAP = re.compile(r"[ \-‐]")
ACRONYM = re.compile(r"([A-Z]{2,6})((?:['’]?s)?)")
TAG = re.compile(r"<[^<>]{1,40}>")


def outside_tags(text: str, fn: Callable[[str], str]) -> str:
    """*fn* applied to the text between inline tags such as ``<laugh>``; the tags kept."""
    out, p = [], 0
    for m in TAG.finditer(text):
        out += [fn(text[p:m.start()]), m.group(0)]
        p = m.end()
    return "".join(out + [fn(text[p:])])


def arpa_to_ipa(pron: str) -> str:
    """ARPAbet to the hint IPA: one symbol per phone, the stress mark before its vowel."""
    out = []
    for ph in pron.split():
        base, st = ph.rstrip("012"), ph[len(ph.rstrip("012")):]
        out.append(STRESS.get(st, "") + (UNSTRESSED[base] if st == "0" and base in UNSTRESSED else ARPA_IPA[base]))
    return "".join(out)


def spell_arpa(letters: str, suffix: str = "") -> str:
    """ARPAbet of letters said one by one, the last one stressed; a plural s adds Z."""
    out = []
    for i, c in enumerate(letters):
        ph = LETTER_ARPA[c].split()
        v = next(j for j, x in enumerate(ph) if x in VOWELS)
        out += [x + ("1" if i == len(letters) - 1 and j == v else "2" if j == v else "0") if x in VOWELS else x
                for j, x in enumerate(ph)]
    return " ".join(out + (["Z"] if suffix else []))


def fold(word: str) -> str:
    return unicodedata.normalize("NFKD", word.replace("’", "'")).encode("ascii", "ignore").decode().lower()


class EnglishLexicon:
    """Names, brands, loanwords and letter-by-letter abbreviations as ``/IPA/`` hints.

    Whole-word matches, longest entry first. Case and accents are folded unless an entry is
    marked ``exact``. An abbreviation is spelled only in mixed-case text: in a heading or in
    shouting, the capitals are words.
    """

    def __init__(self, lexicon: str, acronyms: str):
        self.acronyms: Dict[str, bool] = {}
        with open(acronyms, encoding="utf-8") as f:
            for line in f:
                if line.strip() and not line.startswith("#"):
                    name, *form = line.split()
                    self.acronyms[name] = form == ["joined"]
        self.entries: Dict[tuple, List[List[str]]] = {}
        with open(lexicon, encoding="utf-8") as f:
            for line in f:
                if not line.strip() or line.startswith("#"):
                    continue
                name, arpa, case = line.rstrip("\n").split("\t")[:3]
                words = LEX_WORD.findall(name)
                key = ("exact",) + tuple(words) if case == "exact" else tuple(fold(w) for w in words)
                self.entries[key] = [p.split() for p in arpa.split("|")]
        self.longest = max(len(k) for k in self.entries)

    def spelled(self, word: str, text: str) -> Optional[List[str]]:
        m = ACRONYM.fullmatch(word)
        if not m or m.group(1) not in self.acronyms:
            return None
        letters = [c for c in text if c.isalpha()]
        if letters and sum(c.isupper() for c in letters) / len(letters) > 0.5:
            return None
        name, suffix = m.groups()
        if self.acronyms[name]:
            return [arpa_to_ipa(spell_arpa(name, suffix))]
        return [arpa_to_ipa(spell_arpa(c, suffix if i == len(name) - 1 else "")) for i, c in enumerate(name)]

    def lookup(self, words: Sequence[str]) -> Optional[List[str]]:
        tries = [(list(words), None)]
        if re.search(r"['’]s$", words[-1]):
            tries.append((list(words[:-1]) + [words[-1][:-2]], "s"))
        for ws, suffix in tries:
            prons = self.entries.get(("exact",) + tuple(ws)) or self.entries.get(tuple(fold(w) for w in ws))
            if prons:
                prons = [list(p) for p in prons]
                if suffix:
                    last = prons[-1][-1].rstrip("012")
                    prons[-1] += ["IH0", "Z"] if last in ("S", "Z", "SH", "ZH", "CH", "JH") else \
                        (["S"] if last in ("P", "T", "K", "F", "TH") else ["Z"])
                return [arpa_to_ipa(" ".join(p)) for p in prons]
        return None

    def apply(self, text: str) -> str:
        return outside_tags(text, self._apply)

    def _apply(self, text: str) -> str:
        text = re.sub(r"\blibra(\s+)tts\b", r"Libra\1TTS", text, flags=re.I)
        text = re.sub(r"\btts\b", "TTS", text, flags=re.I)
        toks, out, pos, i = list(LEX_WORD.finditer(text)), [], 0, 0
        while i < len(toks):
            for n in range(min(self.longest, len(toks) - i), 0, -1):
                seq = toks[i:i + n]
                if all(LEX_GAP.fullmatch(text[a.end():b.start()]) for a, b in zip(seq, seq[1:])):
                    ipa = self.lookup([t.group(0) for t in seq]) or (
                        self.spelled(seq[0].group(0), text) if n == 1 else None)
                    if ipa:
                        break
            else:
                i += 1
                continue
            out.append(text[pos:seq[0].start()])
            if len(seq) == 1:
                out.append(" ".join("/" + p + "/" for p in ipa))
            else:
                for j, (t, p) in enumerate(zip(seq, ipa)):
                    out += ([text[seq[j - 1].end():t.start()]] if j else []) + ["/" + p + "/"]
            pos, i = seq[-1].end(), i + n
        return "".join(out + [text[pos:]])


# ----------------------------------------------------------------------------- Japanese
NUM = re.compile(r"[０-９．]+")
HALF = {c: c - 0xFEE0 for c in list(range(0xFF10, 0xFF1A)) + list(range(0xFF21, 0xFF3B)) + list(range(0xFF41, 0xFF5B))}
HAN = re.compile(r"[㐀-鿿豈-﫿々]")
JA_RUN = re.compile(r"[぀-ヿㇰ-ㇿ㐀-鿿豈-﫿々〆〇ー0-9０-９.．,，、。・「」『』（）！？〜…%％]+")


def _reading(read: str, pron: str) -> str:
    """The dictionary reading, unless the spoken one differs beyond long-vowel marks (三本 さんぼん)."""
    pron = pron.replace("’", "")
    if len(read) == len(pron) and all(r == p or p == "ー" for r, p in zip(read, pron)):
        return read
    return pron


def _kana_run(run: str, run_frontend: Callable[[str], list]) -> str:
    def nf(x):
        return unicodedata.normalize("NFKC", x)
    out, p = [], 0
    for n in run_frontend(run):
        s = n["string"]
        orig = run[p:p + len(s)] if p >= 0 and nf(run[p:p + len(s)]) == nf(s) else None
        p = p + len(s) if orig is not None else -1
        if (HAN.search(s) or NUM.fullmatch(s)) and n["read"] not in ("", "*", "、"):
            # katakana to hiragana
            out.append("".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c
                               for c in _reading(n["read"], n["pron"])))
        else:
            out.append(orig if orig is not None else s.translate(HALF))
    return "".join(out)


def _kana_long(run: str, run_frontend: Callable[[str], list], limit: int = 300) -> str:
    out = []
    while run:  # OpenJTalk fails on very long runs: cut after 。！？ or 、
        k = len(run) if len(run) <= limit else max(run.rfind(c, 0, limit) for c in "。！？、") + 1 or limit
        out.append(_kana_run(run[:k], run_frontend))
        run = run[k:]
    return "".join(out)


def to_kana(text: str, run_frontend: Callable[[str], list]) -> str:
    """Each kanji or number word as its hiragana reading; kana, Latin text and tags as written."""
    def seg(t):
        return JA_RUN.sub(lambda m: _kana_long(m.group(0), run_frontend)
                          if HAN.search(m.group(0)) or re.search(r"[0-9０-９]", m.group(0))
                          else m.group(0), t)
    return outside_tags(text, seg)


# ----------------------------------------------------------------------------- Chinese
def is_han_multichar(s: str) -> bool:
    return len(s) > 1 and all("一" <= c <= "鿿" for c in s)


class ChineseSplit:
    """Rare multi-character Han tokens of the text part replaced by one token per character."""

    def __init__(self, path: str, tokenizer: BPETokenizer):
        with open(path, encoding="utf-8") as f:
            self.rare = frozenset(json.load(f)["ids"])
        self.tokenizer = tokenizer
        self._pieces: Dict[int, Optional[List[int]]] = {}

    def __call__(self, ids: Sequence[int]) -> List[int]:
        a, out = list(ids), []
        for t in a[3:-5]:
            if t in self.rare:
                if t not in self._pieces:
                    s = self.tokenizer.decode([t], skip_special_tokens=False)
                    self._pieces[t] = ([i for c in s for i in self.tokenizer.tokenize(c)]
                                       if is_han_multichar(s) else None)
                if self._pieces[t] is not None:
                    out += self._pieces[t]
                    continue
            out.append(t)
        return a[:3] + out + a[-5:]


# ----------------------------------------------------------------------------- languages, splitting
SCRIPTS = [("ja", re.compile(r"[぀-ヿ]")), ("ko", re.compile(r"[가-힯ᄀ-ᇿ]")), ("zh", HAN),
           ("hi", re.compile(r"[ऀ-ॣ०-ॿ]")), ("pa", re.compile(r"[਀-੿]")), ("bn", re.compile(r"[ঀ-৿]")),
           ("ur", re.compile(r"[ٹڈڑںےۓہھ]")), ("ar", re.compile(r"[؀-ۿ]")), ("ru", re.compile(r"[Ѐ-ӿ]"))]
ABBREV = {"mr", "mrs", "ms", "dr", "st", "prof", "sr", "jr", "vs", "etc", "e.g", "i.e", "no", "fig", "vol", "mt", "approx"}
SENT = re.compile(r".+?(?:[.!?…]+[\"'”’)\]]*(?=\s|$)|[。！？؟।॥]+[」』”’)）]*|$)", re.S)
LATIN = re.compile(r"[A-Za-zÀ-ɏ]")


def detect_language(text: str) -> str:
    """The language of *text* by its script. Latin script counts as English."""
    for lang, rx in SCRIPTS:
        if rx.search(text):
            return lang
    return "en"


def _abbrev_end(s: str) -> bool:
    """True for a period that does not end a sentence: "Dr.", "J.", "e.g.", "U.S."."""
    if not s.endswith("."):
        return False
    w = s.rsplit(None, 1)[-1][:-1]
    return (len(w) == 1 and w.isupper()) or w.lower() in ABBREV or \
        ("." in w and all(len(x) == 1 for x in w.split(".")))


def sentences(text: str) -> List[str]:
    out: List[str] = []
    for m in SENT.finditer(text.strip()):
        s = m.group(0).strip()
        if s and out and _abbrev_end(out[-1]):
            out[-1] += " " + s
        elif s:
            out.append(s)
    return out


def sentence_language(s: str, ja: bool = False, ur: bool = False) -> Optional[str]:
    """The script most letters of *s* are in (Latin is English); None without letters.

    Han is Japanese next to kana, or when *ja* says the text has kana elsewhere. Arabic
    script is Urdu when *ur* says the text has letters only Urdu uses.
    """
    sc = dict(SCRIPTS)
    n = {lang: len(sc[lang].findall(s)) for lang in ("ko", "hi", "pa", "bn", "ar", "ru")}
    kana = len(sc["ja"].findall(s))
    n["ja" if kana or ja else "zh"] = kana + len(HAN.findall(s))
    n["en"] = len(LATIN.findall(s))
    lang = max(n, key=n.get)
    if not n[lang]:
        return None
    return "ur" if lang == "ar" and ur else lang


def language_runs(text: str) -> List[Tuple[str, str]]:
    """*text* as (language, text) runs, one language per sentence, neighbours joined.

    A sentence without letters stays with the one before it. Text in one language is one
    run, as written.
    """
    sc = dict(SCRIPTS)
    ja, ur = bool(sc["ja"].search(text)), bool(sc["ur"].search(text))
    runs: List[list] = []
    lead: List[str] = []
    for line in text.splitlines():
        for s in sentences(line):
            lang = sentence_language(s, ja, ur)
            if lang is None and not runs:
                lead.append(s)
            elif runs and lang in (None, runs[-1][0]):
                runs[-1][1].append(s)
            else:
                runs.append([lang, lead + [s]])
                lead = []
    if len(runs) <= 1:
        return [(runs[0][0] if runs else detect_language(text), text)] if text.strip() else []
    return [(lang, ("" if lang in ("ja", "zh") else " ").join(p)) for lang, p in runs]


def _pieces(s: str, budget: int) -> List[str]:
    """A sentence longer than *budget* cut at clause marks, else between words."""
    if len(s) <= budget:
        return [s]
    parts = [p for p in re.split(r"(?<=[,;:，、；：])\s*", s) if p]
    if len(parts) == 1:
        words = s.split(" ") if " " in s else list(s)
        joiner = " " if " " in s else ""
        parts, cur = [], ""
        for w in words:
            if cur and len(cur) + len(w) + 1 > budget:
                parts.append(cur)
                cur = w
            else:
                cur = cur + joiner + w if cur else w
        return parts + ([cur] if cur else [])
    out = []
    for p in parts:
        out += _pieces(p, budget) if len(p) > budget else [p]
    return out


def split_utterances(text: str, chars_per_second: float, max_seconds: float = MAX_SECONDS) -> List[str]:
    budget = max(20, int(chars_per_second * max_seconds))
    units = [p for s in sentences(text) for p in _pieces(s, budget)]
    out, cur = [], ""
    for u in units:
        sep = "" if re.match(r"[぀-ヿ㐀-鿿]", u) else " "
        if cur and len(cur) + len(sep) + len(u) > budget:
            out.append(cur)
            cur = u
        else:
            cur = cur + sep + u if cur else u
    return out + ([cur] if cur else [])


# ----------------------------------------------------------------------------- audio
def frame_loudness(audio: np.ndarray, samples_per_frame: int, silence_db: float = -50.0) -> np.ndarray:
    """True for each whole frame of *audio* whose RMS is above *silence_db* dBFS."""
    k = len(audio) // samples_per_frame
    power = np.square(audio[:k * samples_per_frame].reshape(k, samples_per_frame).astype(np.float64)).mean(1)
    return power > 10 ** (silence_db / 10)


def end_run_on(audio: np.ndarray, estimated_frames: float, sample_rate: int = 24000, frame_rate: float = 12.5,
               silence_db: float = -50.0, silent_s: float = 3.5, min_fraction: float = 0.3,
               tail_s: float = 0.35) -> np.ndarray:
    """*audio* cut where the voice kept padding a finished utterance with near-silence.

    Once speech has been heard, *silent_s* of near-silent frames end the utterance, but not
    before *min_fraction* of its estimated frames. *tail_s* of the silence after the last
    voiced frame stays (``api.py:15``).
    """
    n = int(round(sample_rate / frame_rate))
    loud = frame_loudness(audio, n, silence_db)
    need = max(1, int(round(silent_s * frame_rate)))
    voiced, run, last = False, 0, 0
    for i, v in enumerate(loud):
        if v:
            voiced, run, last = True, 0, i + 1
        elif voiced:
            run += 1
            if run >= need and i + 1 >= min_fraction * estimated_frames:
                return audio[:last * n + int(round(tail_s * sample_rate))]
    return audio


def decoder_state_inputs(session: onnxruntime.InferenceSession) -> List[Tuple[str, Tuple[int, ...]]]:
    """The causal-state inputs of the decoder graph, by name and shape.

    Every input except ``codes`` and ``start`` is state, and the graph returns its next
    value as ``new_<name>``. The state starts at zero, so each shape must be fixed.
    """
    state = []
    for i in graph_inputs(session).values():
        if i.name in ("codes", "start"):
            continue
        if not all(isinstance(d, int) for d in i.shape):
            raise ValueError(f"Libra-TTS decoder state {i.name!r} has no fixed shape: {i.shape}")
        state.append((i.name, tuple(i.shape)))
    return state


def _spinless_options(threads: Optional[int]) -> onnxruntime.SessionOptions:
    # the graphs run in turns a few ms long, and spinning thread pools fight over the cores
    # (onnx_backend.py:26)
    so = onnxruntime.SessionOptions()
    if threads:
        so.intra_op_num_threads = int(threads)
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return so


class LibraTTSAdapter(BaseOnnxAdapter):
    """Adapter for Libra-TTS (talker + residual predictor + 12.5 Hz codec decoder)."""
    PACE_CONTROL = False  # a codec language model: the model decides when the speech ends
    READS_TEXT = True
    # the OpenJTalk entry point, imported on the first Japanese text
    MEMOIZED_WRITES = {"kana": frozenset({"_run_frontend"})}

    def __init__(self):
        self.predictor: Optional[onnxruntime.InferenceSession] = None
        self.decoder: Optional[onnxruntime.InferenceSession] = None
        self.tokenizer: Optional[BPETokenizer] = None
        self.cfg: Optional[Dict[str, Any]] = None
        self.english: Optional[EnglishLexicon] = None
        self.chinese: Optional[ChineseSplit] = None
        self.speaker: str = ""
        self.language: str = "auto"
        self._run_frontend: Optional[Callable[[str], list]] = None

    def default_params(self) -> Dict[str, float]:
        sampling = dict(self.cfg["sampling"]) if self.cfg else DEFAULT_SAMPLING
        return {k: float(v) for k, v in sampling.items() if k != "min_new_frames"}

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def configure(self, voice_config: Any) -> None:
        """Open the predictor and decoder graphs and read the model's config and text files."""
        ep = voice_config.engine_params
        providers, threads = ep.get("providers"), ep.get("threads")
        for attribute, key in (("predictor", "predictor_path"), ("decoder", "decoder_path")):
            if getattr(self, attribute) is None and ep.get(key):
                setattr(self, attribute, make_session(ep[key], providers=providers,
                                                      sess_options=_spinless_options(threads)))
        if self.cfg is None and ep.get("libra_config_path"):
            with open(ep["libra_config_path"], encoding="utf-8") as f:
                self.cfg = json.load(f)
        if self.tokenizer is None and ep.get("bpe_tokenizer_path"):
            self.tokenizer = BPETokenizer(ep["bpe_tokenizer_path"])
        if self.english is None and ep.get("en_lexicon_path") and ep.get("en_acronyms_path"):
            self.english = EnglishLexicon(ep["en_lexicon_path"], ep["en_acronyms_path"])
        if self.chinese is None and self.tokenizer is not None and ep.get("zh_rare_tokens_path"):
            self.chinese = ChineseSplit(ep["zh_rare_tokens_path"], self.tokenizer)

        self.speaker = str(ep.get("speaker", "")).lower()
        if self.cfg is not None:
            self.speaker = self.speaker or self.cfg["default_voice"]
            self.voice_id(self.speaker)
        self.language = self.resolve_language(ep.get("language"))

    def voice_id(self, speaker: str) -> int:
        voices = {v["name"]: v["id"] for v in self.cfg["voices"]}
        if speaker.lower() not in voices:
            raise ValueError(f"Libra-TTS has no voice {speaker!r}; one of {', '.join(voices)}")
        return voices[speaker.lower()]

    def resolve_language(self, lang: Optional[str]) -> str:
        """The ISO code of *lang* (``"es-ES"`` gives ``"es"``), or ``"auto"`` when unset."""
        if not lang or str(lang).lower() == "auto":
            return "auto"
        code = str(lang).replace("_", "-").split("-")[0].lower()
        if self.cfg is not None and code not in self.cfg["languages"]:
            raise ValueError(f"Libra-TTS has no language {lang!r}; one of {', '.join(sorted(self.cfg['languages']))}")
        return code

    def _require(self) -> None:
        for attribute, key in (("predictor", "predictor_path"), ("decoder", "decoder_path"),
                               ("cfg", "libra_config_path"), ("tokenizer", "bpe_tokenizer_path"),
                               ("english", "en_lexicon_path"), ("chinese", "zh_rare_tokens_path")):
            if getattr(self, attribute) is None:
                raise RuntimeError(f"Libra-TTS voice missing {key} in engine_params")

    # ------------------------------------------------------------------
    # Text
    # ------------------------------------------------------------------

    def kana(self, text: str) -> str:
        if self._run_frontend is None:
            try:
                from pyopenjtalk import run_frontend
            except ImportError as e:
                raise ImportError("Libra-TTS reads Japanese through pyopenjtalk-plus; "
                                  "install it with `pip install phoonnx[ja]`") from e
            self._run_frontend = run_frontend
        return to_kana(text, self._run_frontend)

    def utterances(self, text: str, lang: str) -> List[str]:
        """*text* split into utterances, each as the model reads it (``frontend.py:363``)."""
        cps = self.cfg["languages"][lang]["chars_per_second"]
        unknown = {t for t in TAG.findall(text) if t not in self.cfg.get("tags", [])}
        if unknown:
            LOG.warning("Libra-TTS was not trained on the tags %s", " ".join(sorted(unknown)))
        text = re.sub(r"(<[^<>]{1,40}>)(?=\S)", r"\1 ", text)
        out = []
        for u in split_utterances(" ".join(text.split()) if lang not in ("ja", "zh") else text.strip(), cps):
            out.append(self.english.apply(u) if lang == "en" else self.kana(u) if lang == "ja" else u)
        return out

    def encode(self, utterance: str, lang: str) -> List[int]:
        ids = self.tokenizer.tokenize(f"<|im_start|>assistant\n{utterance}<|im_end|>\n<|im_start|>assistant\n")
        return self.chinese(ids) if lang == "zh" else ids

    def plan(self, text: str, language: Optional[str] = None) -> List[Tuple[str, str]]:
        """The (language, utterance) pairs of *text*. An explicit language reads all of it."""
        self._require()
        lang = self.resolve_language(language) if language else self.language
        runs = language_runs(text) if lang == "auto" else [(lang, text)]
        return [(lg, u) for lg, t in runs for u in self.utterances(t, lg)]

    def estimated_frames(self, utterance: str, lang: str) -> float:
        return len(utterance) / self.cfg["languages"][lang]["chars_per_second"] * self.cfg["frame_rate"]

    def read_text(self, text: str, voice: Any, config: Any, stages: Any) -> Iterator[Any]:
        from phoonnx.encoders import Utterance
        language = config.extra.get("language")
        for index, (lang, utterance) in enumerate(self.plan(text, language)):
            yield Utterance(text=utterance, symbols=None, ids=tuple(self.encode(utterance, lang)),
                            params={"language": lang, "utterance_index": index,
                                    "estimated_frames": self.estimated_frames(utterance, lang)})

    def encode_text(self, text: str, voice: Any, syn_config: Any) -> List[List[int]]:
        return [self.encode(u, lang) for lang, u in self.plan(text, syn_config.extra.get("language"))]

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    def _talker(self, session, prompt: Optional[Dict[str, np.ndarray]], codes: Optional[np.ndarray], k, v):
        groups = self.cfg["num_code_groups"]
        empty = {"text_ids": np.zeros((1, 0), np.int64), "text_mask": np.zeros((1, 0), np.float32),
                 "codec_ids": np.zeros((1, 0), np.int64), "codec_mask": np.zeros((1, 0), np.float32)}
        feed = {**(prompt or empty),
                "codes": (np.zeros((0, groups)) if codes is None else codes).astype(np.int64)[None],
                "past_k": k, "past_v": v}
        return session.run(None, feed)  # h, logits, present_k, present_v

    def _residuals(self, h: np.ndarray, c0: int, seed: int, frame: int, s: Dict[str, Any]) -> List[int]:
        """Codes 1..15 of a frame. Positions 0 (talker hidden) and 1 (code 0) give code 1;
        position g+1 gives code g+1 (``onnx_backend.py:54``)."""
        p = self.cfg["predictor"]
        k = v = np.zeros((p["layers"], 1, p["kv_heads"], 0, p["head_dim"]), np.float32)
        _, k, v = self.predictor.run(None, {"h": h, "code": np.array([c0], np.int64), "past_k": k, "past_v": v})
        codes, code = [c0], c0
        for g in range(1, self.cfg["num_code_groups"]):
            lg, k, v = self.predictor.run(None, {"h": h, "code": np.array([code], np.int64),
                                                 "past_k": k, "past_v": v})
            code = sample(residual_code(lg[0], s), seed, frame, g)
            codes.append(code)
        return codes

    def generate_frames(self, session, prompt: Dict[str, np.ndarray], seed: int, max_frames: int,
                        s: Dict[str, Any]) -> Iterator[List[int]]:
        """The 16 codes of each frame until EOS or *max_frames* (``onnx_backend.py:66``)."""
        t = self.cfg["talker"]
        eos = self.cfg["codec_ids"]["eos"]
        suppressed = tuple(self.cfg["suppressed_code0"])
        z = np.zeros((t["layers"], 1, t["kv_heads"], 0, t["head_dim"]), np.float32)
        h, lg, k, v = self._talker(session, prompt, None, z, z)
        seen = np.zeros(lg.shape[-1], bool)
        for f in range(max_frames):
            c0 = sample(first_code(lg[0], seen, f, s, eos, suppressed), seed, f, 0)
            if c0 == eos:
                return
            seen[c0] = True
            codes = self._residuals(h, c0, seed, f, s)
            yield codes
            if f + 1 < max_frames:
                h, lg, k, v = self._talker(session, None, np.array([codes]), k, v)

    def decode_stream(self, frames: Iterator[List[int]]) -> Iterator[np.ndarray]:
        """The waveform of *frames*, decoded :data:`DECODE_CHUNK` frames per call."""
        state_inputs = decoder_state_inputs(self.decoder)
        state = {n: np.zeros(shape, np.float32) for n, shape in state_inputs}
        names = ["wave"] + ["new_" + n for n, _ in state_inputs]
        start, chunk = 0, []

        def run(codes):
            nonlocal state
            c = np.clip(np.asarray(codes, np.int64), 0, None)[None]
            r = self.decoder.run(names, {"codes": c, "start": np.array([start], np.int64), **state})
            state = dict(zip((n for n, _ in state_inputs), r[1:]))
            return r[0][0].astype(np.float32)

        for codes in frames:
            chunk.append(codes)
            if len(chunk) == DECODE_CHUNK:
                yield run(chunk)
                start, chunk = start + DECODE_CHUNK, []
        if chunk:
            yield run(chunk)

    def trim_stream(self, chunks: Iterator[np.ndarray], estimated_frames: float) -> Iterator[np.ndarray]:
        """:func:`end_run_on` applied while the audio arrives.

        Audio past the last voiced frame is held back until speech resumes or the run of
        silence ends the utterance; then only *tail_s* of it is kept and generation stops.
        The joined output equals ``end_run_on`` of the whole waveform.
        """
        sr, fr = self.cfg["sample_rate"], self.cfg["frame_rate"]
        n = int(round(sr / fr))
        need = max(1, int(round(3.5 * fr)))
        tail = int(round(0.35 * sr))
        held: List[np.ndarray] = []  # audio after the last voiced frame
        voiced, run, frame = False, 0, 0
        for chunk in chunks:
            whole = (len(chunk) // n) * n
            for j, loud in enumerate(frame_loudness(chunk, n)):
                frame += 1
                held.append(chunk[j * n:(j + 1) * n])
                if loud:
                    voiced, run = True, 0
                    yield np.concatenate(held)
                    held = []
                elif voiced:
                    run += 1
                    if run >= need and frame >= 0.3 * estimated_frames:
                        yield np.concatenate(held)[:tail]
                        return
            if whole < len(chunk):
                held.append(chunk[whole:])
        if held:
            yield np.concatenate(held)

    def synthesize_stream(self, request: AdapterSynthesisRequest,
                          session: onnxruntime.InferenceSession) -> Iterator[AdapterSynthesisResult]:
        self._require()
        params = request.params
        speaker = str(params.get("speaker") or self.speaker)
        lang = self.resolve_language(params.get("language")) if params.get("language") else self.language
        ids = [int(i) for i in np.asarray(request.phoneme_ids).reshape(-1)]
        if lang == "auto":
            lang = detect_language(self.tokenizer.decode(ids[3:-5]))
        instruction = style_text(self.cfg, params.get("style"), params.get("pace"))
        style_ids = self.tokenizer.tokenize(f"<|im_start|>user\n{instruction}<|im_end|>\n") if instruction else None
        lang_id = self.cfg["languages"][lang]["id"]
        prompt = build_prompt(self.cfg, ids, self.voice_id(speaker), lang_id, style_ids)

        estimated = params.get("estimated_frames")
        if estimated is None:
            estimated = self.estimated_frames(self.tokenizer.decode(ids[3:-5]), lang)
        cap = min(self.cfg["max_frames"], int(float(estimated) * 2.5) + 75)
        seed = utterance_seed(int(params.get("seed", 0)), int(params.get("utterance_index", 0)))
        s = {**DEFAULT_SAMPLING, **self.cfg["sampling"],
             **{k: params[k] for k in DEFAULT_SAMPLING if k in params}}

        frames = self.generate_frames(session, prompt, seed, cap, s)
        for audio in self.trim_stream(self.decode_stream(frames), float(estimated)):
            if len(audio):
                yield AdapterSynthesisResult(audio=audio)

    def synthesize(self, request: AdapterSynthesisRequest,
                   session: onnxruntime.InferenceSession) -> AdapterSynthesisResult:
        parts = [r.audio for r in self.synthesize_stream(request, session)]
        if not parts:
            LOG.warning("Libra-TTS produced no audio for this utterance")
        return AdapterSynthesisResult(audio=np.concatenate(parts) if parts else np.zeros(0, np.float32))

    # build_feed_dict / parse_outputs are required by the ABC but unused: synthesize()
    # drives the autoregressive loops directly.
    def build_feed_dict(self, request: AdapterSynthesisRequest,
                        session: onnxruntime.InferenceSession) -> Dict[str, np.ndarray]:
        raise NotImplementedError("Libra-TTS is autoregressive: use synthesize()")

    def parse_outputs(self, outputs: List[np.ndarray],
                      request: AdapterSynthesisRequest,
                      output_names: Optional[List[str]] = None) -> AdapterSynthesisResult:
        raise NotImplementedError("Libra-TTS is autoregressive: use synthesize()")

    @staticmethod
    def detect(config: Optional[Dict[str, Any]] = None,
               session: Optional[onnxruntime.InferenceSession] = None) -> bool:
        return bool(config and config.get("engine") == "libratts")
