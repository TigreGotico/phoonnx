"""The files of a voice: those a voice index entry names, and the inputs and outputs of an ONNX graph."""
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple


# the text-path keys that phoonnx reads from a voice index entry with no config.json
INDEX_OVERRIDES = ("phoneme_type", "alphabet", "phonemizer_model")


def index_overrides(entry: Dict[str, Any]) -> Dict[str, str]:
    """The ``overrides`` of :func:`standalone_example` for the voice index *entry*.

    A voice with a config.json reads its text path from that file, so only an
    entry with no ``config_url`` gives the keys of :data:`INDEX_OVERRIDES`.
    """
    if entry.get("config_url"):
        return {}
    return {key: entry[key] for key in INDEX_OVERRIDES if entry.get(key)}


def index_files(entry: Dict[str, Any], live: Callable[[str], str] = lambda url: url,
                io: bool = False) -> Dict[str, Dict[str, Any]]:
    """The files of a voice index entry, by key, as ``{"repo", "file"}``.

    The keys are ``model``, every other ``*_url`` key of the entry without its
    ``_url`` suffix, and every key of ``aux_model_urls``. ``live`` maps an index
    URL to the URL of the file in the repo that holds it now. With ``io``, each
    ONNX file also gets the ``inputs`` and ``outputs`` that :func:`onnx_io` reads,
    and a template checks the names it feeds against them.
    """
    urls = {"model": entry["model_url"]}
    urls.update({key.removesuffix("_url"): url for key, url in entry.items()
                 if key.endswith("_url") and key != "model_url" and isinstance(url, str)})
    urls.update(entry.get("aux_model_urls") or {})
    files = {}
    for key, url in urls.items():
        match = re.fullmatch(r"https://huggingface\.co/([^/]+/[^/]+)/resolve/[^/]+/(.+)", live(url))
        if match:
            files[key] = {"repo": match.group(1), "file": match.group(2)}
            if io and match.group(2).endswith(".onnx"):
                files[key].update(onnx_io(match.group(1), match.group(2)))
    return files


def _varint(data: bytes, i: int) -> Tuple[int, int]:
    value = shift = 0
    while True:
        byte = data[i]
        value |= (byte & 0x7F) << shift
        i += 1
        if not byte & 0x80:
            return value, i
        shift += 7


def _fields(data: bytes) -> List[Tuple[int, Any]]:
    """The (field number, value) pairs of a serialized protobuf message."""
    out, i = [], 0
    while i < len(data):
        key, i = _varint(data, i)
        wire = key & 7
        if wire == 0:
            value, i = _varint(data, i)
        elif wire == 2:
            size, i = _varint(data, i)
            value, i = data[i:i + size], i + size
        elif wire in (1, 5):
            value, i = data[i:i + (8 if wire == 1 else 4)], i + (8 if wire == 1 else 4)
        else:
            raise ValueError(f"protobuf wire type {wire}")
        out.append((key >> 3, value))
    return out


def _value_info(data: bytes) -> Optional[Tuple[str, int]]:
    """The name and rank of an ONNX ValueInfoProto, or None if *data* is not one."""
    try:
        fields = dict(_fields(data))
        name = fields[1].decode()
        tensor = dict(_fields(dict(_fields(fields[2]))[1]))
        rank = sum(1 for number, _ in _fields(tensor.get(2, b"")) if number == 1)
    except (KeyError, IndexError, ValueError, TypeError, AttributeError):
        return None
    return (name, rank) if re.fullmatch(r"[A-Za-z_][\w.:/-]*", name) else None


def graph_io(data: bytes) -> Dict[str, Dict[str, int]]:
    """The graph inputs (field 11) and outputs (field 12) found in the bytes of an ONNX file, with their rank."""
    found: Dict[str, Dict[str, int]] = {"inputs": {}, "outputs": {}}
    for tag, kind in ((0x5A, "inputs"), (0x62, "outputs")):
        for match in re.finditer(bytes([tag]), data):
            try:
                size, start = _varint(data, match.start() + 1)
            except IndexError:
                continue
            info = _value_info(data[start:start + size]) if start + size <= len(data) else None
            if info:
                found[kind].setdefault(*info)
    return found


def onnx_io(repo_id: str, filename: str, tail: int = 1 << 20, tries: int = 5) -> Dict[str, Dict[str, int]]:
    """The graph inputs and outputs of an ONNX file on the Hub, by name with their rank.

    An ONNX file serialises the graph's inputs and outputs after its weights, so
    the last megabyte holds them, and one range request reads it. The request
    sends the user's Hub token, as ``hf_hub_download`` does, so a gated repo
    reads and the rate limit is the account's. A rate-limited request is tried
    again after the wait the Hub names, or after a wait that doubles each time.
    """
    import requests
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import build_hf_headers
    headers = {**build_hf_headers(), "Range": f"bytes=-{tail}"}
    for attempt in range(tries):
        response = requests.get(hf_hub_url(repo_id, filename), headers=headers, timeout=60)
        if response.status_code != 429 or attempt == tries - 1:
            break
        wait = response.headers.get("Retry-After", "")
        time.sleep(int(wait) if wait.isdigit() else 10 * 2 ** attempt)
    response.raise_for_status()
    return graph_io(response.content)
