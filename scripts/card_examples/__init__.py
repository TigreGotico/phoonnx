"""Standalone onnxruntime examples for the model cards of phoonnx voices.

A card's example runs the voice with onnxruntime, numpy, huggingface_hub, the
standard library and scriptconv. scriptconv holds the phonemizer the voice was
trained with, so the phonemes match training. A voice that reads its text
(``graphemes``, ``unicode``) also goes through scriptconv, because phoonnx takes
the punctuation, the hyphens and the case of the text from there. A voice that
phoonnx gives Arabic vowel marks before its phonemizer gets them from scriptconv
too. The example writes out the text-to-id step that phoonnx runs for the repo's
``config.json`` (phoneme_id_map, pad, blanks, BOS/EOS), so the reader sees what
the model reads.

The MOSS-TTS-Nano example reads its SentencePiece ``tokenizer.model`` with the
phoonnx reader, so it also needs the phoonnx package.

:func:`standalone_example` renders the example. Both card renderers import it:
``model_card.py`` from the ``scripts`` directory, and the split-repo renderer by
adding that directory to ``sys.path``. The example names the model's feeds by the graph's real
input names, which :func:`onnx_io` reads from the Hub with one range request.

A model of several graphs reads the voice index entry instead of a voice config:
its template in :data:`INDEX_TEMPLATES` writes out what the phoonnx engine does
(tokenisation, prompt, the generation loop with phoonnx's sampling settings, the
codec decode). Such an example may also need the ``tokenizers`` package, and its
first line names it. :data:`REFUSED_ENGINES` names the engines that have no
example, and why.

A config that no template covers raises :class:`UnsupportedExample`, and the
renderer leaves the example out of that card.
"""
from .card_text import (TEXT2SPOKEN, ADDING_A_LANGUAGE, BIFONIA, TEXT2TASHKEEL, BIFONIA_LETTERS, UNNAMED_LANGUAGES,
    READS_PT_MARKS, without_phoonnx, with_phoonnx)
from .common import UnsupportedExample
from .example import INSTALL, standalone_example
from .frontend import PIPER_TOKENS, RAW_TEXT, RAWI
from .index_templates import INDEX_TEMPLATES, REFUSED_ENGINES
from .mel import VOCODER_TYPES
from .neutts import NEUTTS_LM_INPUTS
from .outetts import OUTETTS_LM_INPUTS
from .voice_files import INDEX_OVERRIDES, index_overrides, index_files, graph_io, onnx_io

__all__ = ["ADDING_A_LANGUAGE", "BIFONIA", "BIFONIA_LETTERS", "INDEX_OVERRIDES", "INDEX_TEMPLATES", "INSTALL",
    "NEUTTS_LM_INPUTS", "OUTETTS_LM_INPUTS", "PIPER_TOKENS", "RAWI", "RAW_TEXT", "READS_PT_MARKS",
    "REFUSED_ENGINES", "TEXT2SPOKEN", "TEXT2TASHKEEL", "UNNAMED_LANGUAGES", "UnsupportedExample", "VOCODER_TYPES",
    "graph_io", "index_files", "index_overrides", "onnx_io", "standalone_example", "with_phoonnx",
    "without_phoonnx"]
