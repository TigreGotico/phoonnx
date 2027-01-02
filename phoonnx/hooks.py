"""Hooks: callables of the user that change the text or the symbols of a call.

A hook is a callable with a ``point`` attribute, one of :data:`POINTS`. See ``docs/hooks.md``.
"""
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib.metadata import entry_points
from typing import Any, Callable, List, Mapping, Optional, Sequence, Tuple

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
    can_change_length: bool = True
    """For a ``symbols`` hook: False when the hook must return as many symbols as it got, each in its place.
    That is so when the phonemizer gives a stress, a tone or a language id for each symbol."""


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


def run_symbol_hooks(hooks: Sequence[Hook], context: HookContext, tokenizer: Any, symbols: Sequence[str],
                     text: Optional[str], can_change_length: bool) -> List[str]:
    """*symbols* of one utterance after each of *hooks*.

    A symbol that a hook adds is a key of the symbol map of *tokenizer*. A symbol that
    the hook got and keeps is the tokenizer's to read, in the map or not.

    Without *can_change_length* the utterance has a value for each symbol, so a hook keeps their number.
    """
    context = replace(context, text=text, can_change_length=can_change_length)
    known = tokenizer.vocabulary.char2idx
    symbols = list(symbols)
    for hook in hooks:
        given = set(symbols)
        if tokenizer.add_blank_word:
            given.add(" ")
        result = hook.function(list(symbols), context, **hook.options)
        if result is None or isinstance(result, str):
            raise HookError(f"hook {hook.name}: a symbols hook returns a list of symbols, "
                            f"not {type(result).__name__}")
        result = list(result)
        for symbol in result:
            if symbol not in given and symbol not in known:
                raise HookError(f"hook {hook.name}: symbol {symbol!r} is not in the symbol map of the voice")
        if not can_change_length and len(result) != len(symbols):
            raise HookError(f"hook {hook.name}: this voice has a value for each symbol, so the hook "
                            f"must keep {len(symbols)} symbols, not give {len(result)}")
        symbols = result
    return symbols
