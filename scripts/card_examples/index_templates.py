"""The engines whose example reads the voice index entry."""
from typing import Callable, Dict

from .arktts import arktts
from .chatterbox import chatterbox
from .f5tts import f5tts
from .indic_parler import indic_parler
from .llasa import llasa
from .magpie import magpie
from .mosstts import mosstts
from .neutts import neutts
from .omnivoice import omnivoice
from .orpheus import orpheus
from .outetts import outetts
from .pockettts import pockettts
from .qwen3tts import qwen3tts
from .rapido import rapido
from .sparktts import sparktts
from .supertonic import supertonic


# engines whose example a template writes out whole from the voice index entry: see standalone_example
INDEX_TEMPLATES: Dict[str, Callable[..., str]] = {
    "arktts": arktts,
    "chatterbox": chatterbox,
    "f5tts": f5tts,
    "indic_parler": indic_parler,
    "llasa": llasa,
    "magpie": magpie,
    "mosstts": mosstts,
    "neutts": neutts,
    "omnivoice": omnivoice,
    "orpheus": orpheus,
    "outetts": outetts,
    "pockettts": pockettts,
    "qwen3tts": qwen3tts,
    "rapido": rapido,
    "sparktts": sparktts,
    "supertonic": supertonic,
}


# engines of several graphs with no example, and why: a template that was not run against phoonnx is not shipped
REFUSED_ENGINES: Dict[str, str] = {}
