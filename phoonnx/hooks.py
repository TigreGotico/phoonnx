"""Hooks: callables of the user that change the text or the symbols of a call.

A hook is a callable with a ``point`` attribute, one of :data:`POINTS`. See ``docs/hooks.md``.
"""
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from functools import lru_cache
from importlib.metadata import entry_points
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from phoonnx.errors import HookError

GROUP = "phoonnx.hooks"
"""The entry-point group in which a package registers its hooks."""

POINTS = ("text", "symbols")


@dataclass(frozen=True)
class HookContext:
    """What a hook knows about the call, beside the value that it changes."""

    lang: str
    voice_name: str
    engine: str
    alphabet: str
    sample_rate: int
    text: Optional[str] = None
    """For a ``symbols`` hook, the text of the utterance. None for phonemic input."""
    phonemizer: Optional[str] = None
    """The phonemizer that reads the text: its scriptconv registry name, or its class name.
    None for phonemic input and for an engine that reads the text itself."""
    phonemizer_lang: Optional[str] = None
    """The language code that this phonemizer gets. None where ``phonemizer`` is None."""
    symbol_values: Mapping[str, Tuple[int, ...]] = field(default_factory=dict, hash=False)
    """For a ``symbols`` hook, the values that the phonemizer gives beside the symbols, such as
    ``stress`` or ``language_ids``: one value for each symbol that the hook gets. Empty for most voices."""


@dataclass(frozen=True)
class Hook:
    """One item of ``SynthesisConfig.hooks``, with its callable."""

    name: str
    function: Callable
    options: Mapping[str, Any]


@lru_cache(maxsize=None)
def load_hook(name: str) -> Callable:
    """The object that the installed packages register as *name*, loaded once per process."""
    found = {entry.name: entry for entry in entry_points(group=GROUP)}
    if name not in found:
        raise HookError(f"unknown hook {name!r}; the installed hooks are {sorted(found)}")
    return found[name].load()


def resolve_hooks(items: Sequence[Any]) -> Tuple[List[Hook], List[Hook]]:
    """The ``(text hooks, symbols hooks)`` of *items*, each list in the order of *items*.

    An item is a name, a mapping ``{"name": ..., "options": {...}}`` or a callable.
    """
    resolved: Tuple[List[Hook], List[Hook]] = ([], [])
    for item in items:
        options: Mapping[str, Any] = {}
        if isinstance(item, str):
            name, function = item, load_hook(item)
        elif isinstance(item, Mapping):
            if "name" not in item or set(item) - {"name", "options"}:
                raise HookError(f"a hook mapping has the keys 'name' and 'options', not {sorted(item)}")
            name, options = item["name"], item.get("options", {})
            if not isinstance(name, str) or not isinstance(options, Mapping):
                raise HookError(f"a hook mapping has a str 'name' and a mapping 'options', not {dict(item)!r}")
            function = load_hook(name)
        elif callable(item):
            name, function = repr(item), item
        else:
            raise HookError(f"a hook is a name, a mapping or a callable, not {item!r}")
        try:
            point = function.point
        except AttributeError:
            point = None
        if point not in POINTS:
            raise HookError(f"hook {name}: its point attribute is {point!r}, and must be one of {POINTS}")
        resolved[POINTS.index(point)].append(Hook(name, function, options))
    return resolved


def run_text_hooks(hooks: Sequence[Hook], context: HookContext, text: str) -> str:
    """*text* after each of *hooks*."""
    for hook in hooks:
        text = hook.function(text, context, **hook.options)
        if not isinstance(text, str):
            raise HookError(f"hook {hook.name}: a text hook returns str, not {type(text).__name__}")
    return text


def kept_values(before: Sequence[str], values: Sequence[int], after: Sequence[str]) -> List[int]:
    """*values* of the symbols *before*, in step with the symbols *after*.

    With the same number of symbols, each place keeps its value. Otherwise a symbol that stays keeps
    its value, and so does each symbol of a run that gives place to a run of the same length. Each
    other symbol of *after* is new and gets the neutral value 0, as an id that the tokenizer adds does.
    """
    if len(before) == len(after):
        return list(values)
    kept = [0] * len(after)
    for _, i1, i2, j1, j2 in SequenceMatcher(None, before, after, autojunk=False).get_opcodes():
        if i2 - i1 == j2 - j1:
            kept[j1:j2] = values[i1:i2]
    return kept


def run_symbol_hooks(hooks: Sequence[Hook], context: HookContext, tokenizer: Any, symbols: Sequence[str],
                     text: Optional[str], values: Mapping[str, Sequence[int]]
                     ) -> Tuple[List[str], Dict[str, List[int]]]:
    """``(symbols, values)`` of one utterance after each of *hooks*.

    A symbol that a hook adds is a key of the symbol map of *tokenizer*. A symbol that
    the hook got and keeps is the tokenizer's to read, in the map or not.

    *values* holds one value for each symbol, by name. A hook that returns only symbols leaves
    them to :func:`kept_values`. A hook that returns ``(symbols, values)`` sets them.
    """
    known = tokenizer.vocabulary.char2idx
    symbols = list(symbols)
    values = {name: list(stream) for name, stream in values.items()}
    for hook in hooks:
        given = set(symbols)
        if tokenizer.add_blank_word:
            given.add(" ")
        seen = replace(context, text=text, symbol_values={name: tuple(stream) for name, stream in values.items()})
        result = hook.function(list(symbols), seen, **hook.options)
        own = None
        if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], Mapping):
            result, own = result
        if result is None or isinstance(result, str):
            raise HookError(f"hook {hook.name}: a symbols hook returns a list of symbols, "
                            f"not {type(result).__name__}")
        result = list(result)
        for symbol in result:
            if symbol not in given and symbol not in known:
                raise HookError(f"hook {hook.name}: symbol {symbol!r} is not in the symbol map of the voice")
        if own is None:
            values = {name: kept_values(symbols, stream, result) for name, stream in values.items()}
        else:
            own = {name: list(stream) for name, stream in own.items()}
            lengths = {name: len(stream) for name, stream in own.items()}
            if lengths != dict.fromkeys(values, len(result)):
                raise HookError(f"hook {hook.name}: its values must hold {len(result)} of each of "
                                f"{sorted(values)}, not {lengths}")
            values = own
        symbols = result
    return symbols, values
