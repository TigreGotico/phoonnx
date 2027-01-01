"""The checks of the phonemizer a voice was trained with against what runs."""
import dataclasses
import importlib.metadata
import threading
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Tuple

from scriptconv.frontend import TextFrontend
from scriptconv.phonemizers.base import PhonemizerIdentity

from phoonnx.config import Alphabet
from phoonnx.util import LOG

if TYPE_CHECKING:
    from phoonnx.voice import TTSVoice


def provenance_block(voice: "TTSVoice", name: Optional[str] = None) -> Tuple[Any, Optional[str]]:
    """The recorded identity of language *name* (default: the voice's language), and
    that language when the map holds it."""
    name = voice._languages.entry(voice, name or voice.config.lang_code)
    if name is not None:
        return voice.config.phonemizer_identity_by_lang[name], name
    return voice.config.phonemizer_identity, None


def has_provenance_block(voice: "TTSVoice", name: Optional[str] = None) -> bool:
    recorded = provenance_block(voice, name)[0]
    return not (recorded is None or recorded == {} or voice.config.alphabet == Alphabet.GRAPHEMES)


def start_provenance_check(voice: "TTSVoice", voice_name: str) -> Optional[threading.Thread]:
    """Start :func:`check_provenance` in a daemon thread, or return None when there is nothing to check.

    The frontend is built here, so that the thread and a first synthesis never build it
    twice. Only its ``identity()``, which can take seconds, runs in the thread. A frontend
    that fails to build is built again in the thread, which reports it.
    """
    if not has_provenance_block(voice):
        return None
    try:
        frontend = voice.frontend
    except Exception:
        frontend = None
    thread = threading.Thread(target=check_provenance, args=(voice, voice_name, frontend),
                              name=f"phoonnx-provenance-{voice_name}", daemon=True)
    thread.start()
    return thread


def check_provenance(voice: "TTSVoice", voice_name: str, frontend: Optional[TextFrontend] = None,
                     lang: Optional[str] = None) -> None:
    """Warn when the running phonemizer differs from the one the voice was trained with.

    A field of ``phonemizer_identity`` that differs, by
    :meth:`PhonemizerIdentity.differs_from`, gives one warning, and so does a
    block or a phonemizer that cannot be read. The voice loads in every case.
    A voice with no block, or whose engine reads text, is not checked. *lang*
    compares that entry of the map with the frontend of the entry. A block with
    no ``frontend`` was trained through the backend alone, so it is compared
    with the backend's identity.
    """
    if not has_provenance_block(voice, lang):
        return
    recorded, name = provenance_block(voice, lang)
    try:
        known = {field.name for field in dataclasses.fields(PhonemizerIdentity)}
        trained = PhonemizerIdentity(**{key: value for key, value in recorded.items() if key in known})
        if name is not None:
            frontend = voice._languages.encoder(voice, name).frontend
        elif frontend is None:
            frontend = voice.frontend
        # identity() leaves the engine cache alone. An engine that runs for it, as
        # the tugaphone probe, runs in a child process, so it needs no lock against a synthesis.
        running = frontend.identity()
        if trained.frontend is None:
            # Preprocessing calls the backend directly and records no frontend version.
            running = frontend.backend.identity(running.lang)
    except Exception as err:
        key = "phonemizer_identity" if name is None else f"phonemizer_identity_by_lang[{name!r}]"
        LOG.warning(f"Voice {voice_name}: cannot compare {key} {recorded!r} "
                    f"with the running phonemizer ({err}). The voice loads without the check.")
        return
    differing = "; ".join(
        f"{name}: trained {getattr(trained, name)!r}, running {getattr(running, name)!r}"
        for name in trained.differs_from(running))
    if differing:
        of_lang = "" if name is None else f" for {name}"
        LOG.warning(f"Voice {voice_name} was trained with another phonemizer{of_lang}: {differing}. "
                    "The voice loads, but its pronunciation can differ from training.")


def _missing_revision_packages(blocks: Mapping[str, Any]) -> Dict[str, List[str]]:
    """The packages that a ``name==version`` revision names and that are not installed.

    *blocks* maps a language code to a recorded identity block. The result maps each missing distribution to the
    languages whose revision names it. A revision that is a hash, such as
    ``sc2:...``, names no package.
    """
    missing: Dict[str, List[str]] = {}
    for lang, block in blocks.items():
        revision = block.get("revision") if isinstance(block, Mapping) else None
        if not isinstance(revision, str):
            continue
        for pin in revision.split(";"):
            name = pin.partition("==")[0].strip()
            if "==" not in pin or not name:
                continue
            try:
                importlib.metadata.distribution(name)
            except importlib.metadata.PackageNotFoundError:
                langs = missing.setdefault(name, [])
                if lang not in langs:
                    langs.append(lang)
    return missing


def check_revision_packages(voice: "TTSVoice", voice_name: str) -> None:
    """Warn when a package that the training revision names is not installed.

    A revision of the form ``name==version;...`` names the packages that
    made the training phonemes. A missing one can change the phonemes with
    no error: text2spoken without tugalex reads Portuguese text in another
    way. The check reads ``phonemizer_identity`` and each entry of
    ``phonemizer_identity_by_lang``, and gives one warning for all missing
    packages. The voice loads in every case.
    """
    if voice.config.alphabet == Alphabet.GRAPHEMES or voice.adapter.READS_TEXT is True:
        return
    blocks: Dict[str, Any] = {voice.config.lang_code: voice.config.phonemizer_identity}
    blocks.update(voice.config.phonemizer_identity_by_lang)
    missing = _missing_revision_packages(blocks)
    if not missing:
        return
    names = ", ".join(f"{name} ({', '.join(langs)})" for name, langs in sorted(missing.items()))
    LOG.warning(f"Voice {voice_name} was trained with packages that are not installed: {names}. "
                "The voice loads, but its pronunciation can differ from training. "
                f"Install them: pip install {' '.join(sorted(missing))}")
