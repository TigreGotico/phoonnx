"""The voice files: the HuggingFace cache, direct downloads and the offline fallback."""
import contextlib
import contextvars
import functools
import hashlib
import json
import os
import posixpath
import re
import tempfile
from dataclasses import fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterator, List, Optional, Set, Tuple
from urllib.parse import quote, unquote

import requests
from huggingface_hub import constants as hub_constants, hf_hub_download
from huggingface_hub.constants import HF_HUB_CACHE
from huggingface_hub.errors import (EntryNotFoundError, LocalEntryNotFoundError,
                                    OfflineModeIsEnabled, RepositoryNotFoundError,
                                    RevisionNotFoundError)
from json_database import load_commented_json

from phoonnx._onnx_external import external_data_locations
from phoonnx.util import LOG

if TYPE_CHECKING:
    from phoonnx.model_manager import TTSModelInfo


def _tmp_path(dest: Path) -> Path:
    """Sibling scratch path used while a download is in flight.

    The name is unique per call rather than "<target>.part": two fetches of the
    same artifact would otherwise share one temporary file, interleaving their
    bytes, and whichever lost the race would find it already renamed away.

    Every write goes through here, so this is also where the voice directory is
    created — a voice's directory should exist because something was written
    into it, not because its catalog entry was constructed.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp = tempfile.mkstemp(dir=dest.parent, prefix=dest.name + ".",
                                   suffix=".part")
    os.close(handle)
    # mkstemp creates 0600 and os.replace carries the mode onto the artifact.
    # Models are read by whoever serves them, which is not always the account
    # that downloaded them: a shared HF_HOME, or a prefetch run as another user.
    umask = os.umask(0)
    os.umask(umask)
    os.chmod(tmp, 0o666 & ~umask)
    return Path(tmp)


def parses(path: str) -> bool:
    """Whether the index on disk is readable, by reading it.

    An empty registry has two causes that look identical in memory: a file that
    is genuinely empty, and one the storage layer could not parse. Only the
    second is worth telling an operator about, and a size comparison answers
    neither — ``{}\n`` is three bytes and perfectly valid, an empty file is
    zero and is not.
    """
    try:
        load_commented_json(path)
        return True
    except Exception:
        return False


def _is_cached(path: Path) -> bool:
    """A cached artifact counts only if it exists and is non-empty."""
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


# The hub is asked for a file's metadata before its body. That call is one
# small request, so it should give up long before the body timeout would: a
# blackholed network otherwise stalls the caller for the full body budget
# before the download it is blocking has even started.
_ETAG_TIMEOUT = 10


def _sidecar_url(url: str) -> str:
    """The external-weights URL for ``url``, keeping any query intact.

    The suffix belongs on the path, not on the end of the string: appending it
    to ``model.onnx?download=true`` yields ``download=true_data``, a query the
    hub ignores, so the request comes back as the graph itself. The sidecar
    then looks like it was fetched when it never was, and the graph is handed
    to onnxruntime with its weights missing.
    """
    head, sep, tail = url.partition("?")
    return f"{head}_data{sep}{tail}"


def sidecar_urls(url: str, graph: Optional[Path]) -> List[str]:
    """The URLs of the external-data files that the graph at ``graph`` names.

    onnxruntime reads each file from the folder of the graph, by the name the
    graph gives it, so the files come from the folder of ``url``. Exporters do
    not agree on the names: ``model.onnx_data``, a series ``model.onnx_data_1``
    to ``_6``, ``model_int8.onnx.data`` from onnxruntime quantization. Only a
    graph that cannot be read falls back to the ``<graph>_data`` guess.

    Raises:
        ValueError: the graph names a file outside its own folder.
    """
    if graph is None:
        return [_sidecar_url(url)]
    try:
        locations = external_data_locations(graph)
    except (OSError, ValueError) as e:
        LOG.debug(f"cannot read the external-data names of '{url}', "
                  f"guessing '<graph>_data': {e}")
        return [_sidecar_url(url)]
    head, sep, tail = url.partition("?")
    folder = head.rsplit("/", 1)[0]
    for location in locations:
        parts = location.replace("\\", "/").split("/")
        if parts[0] == "" or ":" in parts[0] or ".." in parts:
            raise ValueError(f"'{url}' names external data outside its folder: "
                             f"{location!r}")
    if not HF_URL.match(head):
        # a location is a literal file name, and a URL reads %, # and ? as syntax
        locations = [quote(location, safe="/") for location in locations]
    return [f"{folder}/{location}{sep}{tail}" for location in locations]


def _expected_size(response) -> Optional[int]:
    """Content-Length of a response, or None when absent/unusable.

    A compressed response is a deliberate ``None``: ``Content-Length`` then
    counts the bytes on the wire, while the stream below yields the decoded
    body, so comparing the two condemns a download that arrived intact.
    """
    headers = response.headers
    encoding = (headers.get("Content-Encoding") or "").strip().lower()
    if encoding and encoding != "identity":
        return None
    raw = headers.get("Content-Length")
    if not isinstance(raw, (str, int)) or isinstance(raw, bool):
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None



def _direct_stream(url: str, dest: Path, timeout: int = 120) -> Path:
    """Stream ``url`` into ``dest`` atomically, outside the shared cache.

    The body is written to a sibling ``.part`` file and only renamed onto
    ``dest`` once it has been fully received (and matches ``Content-Length``,
    when the server sends one), so no run ever sees a truncated artifact. A
    download that fails or is interrupted removes its own scratch file; one
    killed outright — SIGKILL, OOM, power loss — leaves it behind, and nothing
    reclaims it, because a sweep on entry cannot tell an abandoned file from
    one another download is still writing.

    This is the path for a self-hosted or mirrored voice, which the hub client
    cannot serve. It gets a private copy.
    """
    tmp = _tmp_path(dest)
    written = 0
    try:
        with requests.get(url, timeout=timeout, stream=True) as r:
            r.raise_for_status()
            expected = _expected_size(r)
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        written += len(chunk)
        if expected is not None and written != expected:
            raise IOError(f"incomplete download for '{url}': "
                          f"got {written} bytes, expected {expected}")
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, dest)
    return dest


def _direct_dir(url: str) -> Path:
    """Where a file the hub cannot serve is kept.

    Self-hosted and mirrored voices still have to land somewhere, and that
    somewhere has the same requirement as a hub snapshot: a graph and the
    external-data sidecar it names must share one directory, or onnxruntime
    refuses to follow the reference. The directory is keyed by the URL's own
    directory, so files published together stay together.

    It lives inside the HuggingFace cache, not in a phoonnx-owned one. There is
    exactly one place voice files are kept, and ``HF_HOME`` moves all of it.
    """
    base = url.split("?")[0].rsplit("/", 1)[0]
    digest = hashlib.sha256(base.encode("utf-8")).hexdigest()[:32]
    return Path(HF_HUB_CACHE) / "phoonnx-direct" / digest


def _direct_path(url: str, graph_url: Optional[str] = None) -> Path:
    """Where the file at a URL the hub cannot serve is kept.

    The external data of a graph keeps its place relative to the graph, also in a
    subfolder, because onnxruntime reads it there. ``graph_url`` names that graph.
    """
    head = url.split("?")[0]
    if graph_url is None:
        return _direct_dir(url) / (head.rsplit("/", 1)[-1] or "artifact")
    folder = graph_url.split("?")[0].rsplit("/", 1)[0]
    return _direct_dir(graph_url) / unquote(head[len(folder) + 1:])


def resolve(url: str, timeout: int = 120, graph_url: Optional[str] = None) -> Path:
    """Give the local path of ``url``, downloading it once.

    Hub files are fetched with the hub client and used exactly where it puts
    them: one copy per file and revision, in the cache the rest of the machine
    already shares, so a model named by hundreds of voices is stored once and a
    model another program has already pulled is not pulled again. Nothing is
    copied or linked out of it — a graph that names an external-data sidecar
    only loads from the directory that holds both, and that is the hub's.

    A URL the hub cannot serve is streamed into :func:`_direct_dir` instead,
    with a warning, because breaking self-hosted voices costs more than the
    duplicate copy they keep. ``graph_url`` names the graph whose external data
    ``url`` is, so the file lands beside it (:func:`_direct_path`).

    Raises:
        huggingface_hub.errors.EntryNotFoundError: no such file on the hub.
        requests.exceptions.RequestException: the direct download failed.
    """
    cached = _hf_fetch(url, timeout)
    if cached is not None:
        return cached
    LOG.warning(f"not a HuggingFace file URL, so this download is a private copy "
                f"that no other voice or program can share: {url}")
    dest = _direct_path(url, graph_url)
    if _is_cached(dest):
        return dest
    return _direct_stream(url, dest, timeout)


HF_URL = re.compile(
    r"https?://huggingface\.co/(?P<repo>[^/]+/[^/]+)/(?:resolve|raw)/(?P<rev>[^/]+)/(?P<path>.+)")

# Raised by the hub client when the file, not the network, is the problem, and
# when the client is offline with nothing cached. Both mean "no file here".
NO_SUCH_FILE = (EntryNotFoundError, OfflineModeIsEnabled, LocalEntryNotFoundError)


# Each model of a deleted Phoonnx mirror repo (Phoonnx/phoonnx-<family>) has a repo of its own, with
# the model's folder at the repo root. The table maps such a repo to its old mirror, the folder, the
# mirror commit the index pinned (rev), and the files that keep their mirror path (kept: shared files
# from outside the folder). "from" is the id under which an old cache holds the mirror: the route
# reads only models--<from>--... in the local cache and never the network. "also" lists other mirror
# folders that served the same files, each with its commit and its own repo path -> mirror path map.
# A voice is read through a cached mirror only while the cache holds every file the voice names
# there; a voice the cache does not hold comes from its own repo.
_SPLIT_FROM: Dict[str, Dict[str, Any]] = json.loads(
    (Path(__file__).parent / "split_repos.json").read_text(encoding="utf-8"))


_Route = Tuple[str, str, str, Dict[str, str]]


def _mirror_route(repo_id: str, filenames: Set[str]) -> Optional[_Route]:
    """The (mirror id, mirror commit, mirror folder, repo path -> mirror path) through which the
    cache holds every one of ``filenames`` of the split repo ``repo_id``, in one snapshot.
    Reads no network."""
    split = _SPLIT_FROM.get(repo_id)
    if not split:
        return None
    kept = split.get("kept", ())
    main = {name: name if name in kept else f"{split['folder']}/{name}" for name in filenames}
    ways = [(split["rev"], split["folder"], main)] + [
        (other["rev"], posixpath.dirname(next(iter(other["paths"].values()))), other["paths"])
        for other in split.get("also", ())]
    mirror = split["from"]
    snapshot_dir = Path(HF_HUB_CACHE) / f"models--{mirror.replace('/', '--')}" / "snapshots"
    snapshots = list(snapshot_dir.glob("*"))
    for rev, folder, paths in ways:
        if not filenames <= paths.keys():
            continue
        wanted = [paths[name] for name in filenames]
        # The download reads the snapshot at ``rev`` first, so a partial one there is the
        # only one that counts, as in ``_voice_snapshot``.
        pinned = snapshot_dir / rev
        candidates = [pinned] if any((pinned / path).exists() for path in wanted) else snapshots
        if any(_holds(snapshot, wanted) for snapshot in candidates):
            return mirror, rev, folder, paths
    return None


def _holds(snapshot: Path, paths: List[str]) -> bool:
    """Whether ``snapshot`` holds every one of ``paths`` and the external data each graph names.

    A graph whose weights were cut off mid-download must not route through a mirror: once the
    mirror is gone, the missing file would come from another repo's folder, where onnxruntime
    does not look. A graph that cannot be read counts as holding its data.
    """
    for path in paths:
        file = snapshot / path
        if not file.exists():
            return False
        if path.endswith(".onnx"):
            try:
                locations = external_data_locations(file)
            except (OSError, ValueError):
                continue
            if not all((file.parent / location).exists() for location in locations):
                return False
    return True


# The voice whose scope is open.
_VOICE_INFO: contextvars.ContextVar[Optional["TTSModelInfo"]] = \
    contextvars.ContextVar("phoonnx_voice_info", default=None)

# The mirror route of each split repo of the voice being loaded, by (repo id, pinned commit).
_VOICE_ROUTES: contextvars.ContextVar[Optional[Dict[Tuple[str, str], Optional[_Route]]]] = \
    contextvars.ContextVar("phoonnx_voice_routes", default=None)


def fetch_source(repo_id: str, revision: str, filename: str) -> Tuple[str, str, str]:
    """The (repo id, commit, path) to fetch a hub file through. Reads no network.

    A split repo goes through the mirror route that holds the voice's files (or this file,
    outside a voice load); a file the route does not name, such as the external data of its
    graph, follows the folder rule of the route. Any other repo goes through its own id.
    """
    if repo_id in _SPLIT_FROM:
        routes = _VOICE_ROUTES.get()
        if routes is not None and (repo_id, revision) in routes:
            route = routes[(repo_id, revision)]
        else:
            route = _mirror_route(repo_id, {filename})
        if route is None:
            return repo_id, revision, filename
        mirror, rev, folder, paths = route
        if filename in paths:
            return mirror, rev, paths[filename]
        split = _SPLIT_FROM[repo_id]
        if folder == split["folder"] and filename in split.get("kept", ()):
            return mirror, rev, filename
        return mirror, rev, f"{folder}/{filename}"
    return repo_id, revision, filename


# The snapshot an offline load reads in place of a pinned commit the cache does not hold. The
# index pins every file, so a device that cached a voice at an older commit would lose it
# offline after a pin bump; it keeps the voice it has instead. A voice load chooses one
# snapshot per repo and commit that holds every file the voice names there
# (_VOICE_SNAPSHOTS), so a graph and the voice state in another folder of the same repo come
# from the same commit, and two voices cached at different commits each keep their own. A
# file fetched outside a voice load gets one choice per cache folder, pinned commit and
# folder inside the repo (_OFFLINE_SNAPSHOTS), never per file, so a graph and every data
# file it names still come from the same commit.
_VOICE_SNAPSHOTS: Dict[Tuple[Path, str, frozenset], Path] = {}
_OFFLINE_SNAPSHOTS: Dict[Tuple[Path, str, str], Path] = {}


# The hub files of the voice being loaded, by (repo id, pinned commit).
_VOICE_FILES: contextvars.ContextVar[Optional[Dict[Tuple[str, str], Set[str]]]] = \
    contextvars.ContextVar("phoonnx_voice_files", default=None)


@contextlib.contextmanager
def _voice_scope(info: "TTSModelInfo") -> Iterator[None]:
    """Fetch the files of ``info`` so that an offline fallback reads them all from one commit."""
    files: Dict[Tuple[str, str], Set[str]] = {}
    # the vosk dictionary is optional: a load goes on without it, so it does not bind the choice
    urls = [getattr(info, f.name) for f in fields(info)
            if f.name.endswith("_url") and f.name != "dictionary_url"]
    urls += list((info.aux_model_urls or {}).values())
    named: Dict[Tuple[str, str], Set[str]] = {}
    for url in urls:
        match = HF_URL.match(url.split("?")[0]) if isinstance(url, str) else None
        if match:
            named.setdefault((match["repo"], match["rev"]), set()).add(match["path"])
    routes = {key: _mirror_route(key[0], paths) for key, paths in named.items() if key[0] in _SPLIT_FROM}
    route_token = _VOICE_ROUTES.set(routes)
    info_token = _VOICE_INFO.set(info)
    try:
        for (repo, rev), paths in named.items():
            for path in paths:
                repo_id, revision, source_path = fetch_source(repo, rev, path)
                files.setdefault((repo_id, revision), set()).add(source_path)
        files_token = _VOICE_FILES.set(files)
        try:
            yield
        finally:
            _VOICE_FILES.reset(files_token)
    finally:
        _VOICE_ROUTES.reset(route_token)
        _VOICE_INFO.reset(info_token)


def in_voice_scope(method: Callable) -> Callable:
    """Run a :class:`TTSModelInfo` method inside :func:`_voice_scope` of its voice.

    Inside a scope already open for the same voice, the routes chosen at its start stay: choosing
    them again after some files are downloaded could send the rest of the voice elsewhere.
    """
    @functools.wraps(method)
    def scoped(self, *args, **kwargs):
        if _VOICE_INFO.get() is self:
            return method(self, *args, **kwargs)
        with _voice_scope(self):
            return method(self, *args, **kwargs)
    return scoped


def _voice_key(repo_id: str, revision: str, filename: str) -> Optional[Tuple[Path, str, frozenset]]:
    """The :data:`_VOICE_SNAPSHOTS` key of the voice being loaded, if it names files in ``repo_id``
    at ``revision``.

    A file the voice does not name there, such as the external data of its graph, follows the
    same key, so it comes from the snapshot of the files beside it.
    """
    files = _VOICE_FILES.get()
    wanted = files.get((repo_id, revision)) if files is not None else None
    if not wanted:
        return None
    return Path(HF_HUB_CACHE) / f"models--{repo_id.replace('/', '--')}", revision, frozenset(wanted)


def _voice_snapshot(repo_id: str, revision: str, filename: str,
                    record: bool) -> Tuple[bool, Optional[Path]]:
    """The fallback for ``filename`` chosen for the voice being loaded.

    Returns ``(False, None)`` when no voice is being loaded or the voice names no file in
    ``repo_id`` at ``revision``, so the folder rule decides. Otherwise the newest snapshot that
    holds ``filename`` and every file the voice names there is chosen, and none when the
    pinned snapshot holds one of them already, as after an interrupted download. A snapshot
    whose graph lacks the external data it names is passed over, as in :func:`_mirror_route`.
    """
    key = _voice_key(repo_id, revision, filename)
    if key is None:
        return False, None
    repo_dir, _, wanted = key
    needed = wanted | {filename}
    if any((repo_dir / "snapshots" / revision / name).exists() for name in needed):
        return True, None
    chosen = _VOICE_SNAPSHOTS.get(key)
    if chosen is None or not chosen.is_dir():
        holding = [snapshot for snapshot in (repo_dir / "snapshots").glob("*")
                   if snapshot.name != revision and _holds(snapshot, list(needed))]
        if not holding:
            return True, None
        chosen = max(holding, key=lambda snapshot: snapshot.stat().st_mtime)
        if not record:
            path = chosen / filename
            return True, path if path.exists() else None
        _VOICE_SNAPSHOTS[key] = chosen
        LOG.warning(f"{repo_id} is not cached at the pinned commit {revision} and the hub cannot "
                    f"be reached; loading the cached snapshot {chosen.name} instead")
    path = chosen / filename
    return True, path if path.exists() else None


def _offline_snapshot(repo_id: str, revision: str, filename: str,
                      record: bool = True) -> Optional[Path]:
    """The cached ``filename`` from another snapshot of ``repo_id``, for when ``revision`` is not cached.

    The newest snapshot by modification time that holds ``filename``, and the external data
    of ``filename`` when it is a graph, is chosen, never the one
    ``refs/main`` names: a fetch at a commit writes no ref, so ``refs/main`` stays at the last
    commit an unpinned install fetched. Later files of the same folder come from the same
    snapshot or not at all. A folder that the pinned snapshot holds in part, as after an
    interrupted download, never falls back, so its files cannot mix two commits. Reads no
    network. Inside a voice load, :func:`_voice_snapshot` chooses instead.

    ``record`` is False when the caller only measures: the chosen snapshot is then not
    remembered, so a size question cannot make a voice look like it loaded from a fallback
    it never took.
    """
    scoped, path = _voice_snapshot(repo_id, revision, filename, record)
    if scoped:
        return path
    repo_dir = Path(HF_HUB_CACHE) / f"models--{repo_id.replace('/', '--')}"
    folder = posixpath.dirname(filename)
    pinned_folder = repo_dir / "snapshots" / revision / folder
    if pinned_folder.is_dir() and any(entry.is_file() for entry in pinned_folder.iterdir()):
        return None
    key = (repo_dir, revision, folder)
    chosen = _OFFLINE_SNAPSHOTS.get(key)
    if chosen is None or not chosen.is_dir():
        holding = [snapshot for snapshot in (repo_dir / "snapshots").glob("*")
                   if snapshot.name != revision and _holds(snapshot, [filename])]
        if not holding:
            return None
        chosen = max(holding, key=lambda snapshot: snapshot.stat().st_mtime)
        if record:
            _OFFLINE_SNAPSHOTS[key] = chosen
            LOG.warning(f"{repo_id} is not cached at the pinned commit {revision} and the hub cannot "
                        f"be reached; loading the cached snapshot {chosen.name} instead")
    path = chosen / filename
    return path if path.exists() else None


def _hf_fetch(url: str, timeout: int = 120) -> Optional[Path]:
    """Give the shared HuggingFace cache path for ``url``, downloading it once.

    Both hub file forms are understood: ``/resolve/<rev>/`` (the form the voice
    index uses) and ``/raw/<rev>/``, which serves the same bytes for the small
    text artifacts.

    Returns ``None`` for a URL the hub cannot serve — a self-hosted or mirrored
    voice. Those are rare but legitimate, so the caller downloads them
    directly; they just do not get the deduplication.
    """
    match = HF_URL.match(url.split("?")[0])
    if not match:
        return None
    repo_id, revision, path = fetch_source(match["repo"], match["rev"], match["path"])
    try:
        return Path(hf_hub_download(repo_id=repo_id,
                                    filename=path,
                                    revision=revision,
                                    etag_timeout=min(timeout, _ETAG_TIMEOUT)))
    except (LocalEntryNotFoundError, OfflineModeIsEnabled) as error:
        # offline, or the hub did not answer, and the cache lacks this commit
        fallback = _offline_snapshot(repo_id, revision, path)
        if fallback is None:
            pinned_folder = (Path(HF_HUB_CACHE) / f"models--{repo_id.replace('/', '--')}"
                             / "snapshots" / revision / posixpath.dirname(path))
            if pinned_folder.is_dir() and any(entry.is_file() for entry in pinned_folder.iterdir()):
                raise LocalEntryNotFoundError(
                    f"{path} of {repo_id} at commit {revision} is not in the hub cache, and the hub "
                    f"cannot be reached. The cached snapshot of that commit is incomplete, as after "
                    f"an interrupted download, so phoonnx does not mix it with another commit. "
                    f"A download while online repairs it.") from error
            # after an upgrade the index can name a file, such as phoonnx.json, that no
            # cached snapshot holds; the hub client's own message does not say so
            raise LocalEntryNotFoundError(
                f"{path} of {repo_id} at commit {revision} is not in the hub cache, and the hub "
                f"cannot be reached. Connect once so that phoonnx can download it. After a phoonnx "
                f"upgrade, the voice index can name a file that no cached snapshot holds.") from error
        return fallback
    except (RepositoryNotFoundError, RevisionNotFoundError, EntryNotFoundError):
        if (repo_id, revision, path) == (match["repo"], match["rev"], match["path"]):
            raise
        # a deleted mirror: the cached copy, else the repo the index names
        fallback = _offline_snapshot(repo_id, revision, path)
        if fallback is not None:
            return fallback
        return Path(hf_hub_download(repo_id=match["repo"],
                                    filename=match["path"],
                                    revision=match["rev"],
                                    etag_timeout=min(timeout, _ETAG_TIMEOUT)))


def _cached_path(url: str, graph_url: Optional[str] = None) -> Optional[Path]:
    """Local path of ``url`` if it is already downloaded, else None.

    Never touches the network: this answers "how big is what we already
    fetched", and a size question must not be able to start a download or
    block on a hub that is slow to answer.
    """
    if not url:
        return None
    match = HF_URL.match(url.split("?")[0])
    if match:
        repo_id, revision, path = fetch_source(match["repo"], match["rev"], match["path"])
        try:
            return Path(hf_hub_download(repo_id=repo_id,
                                        filename=path,
                                        revision=revision,
                                        local_files_only=True))
        except Exception:
            pass
        # A fallback that _hf_fetch took is what loaded, also when HF_HUB_OFFLINE is
        # unset and the hub was unreachable, so its file is the one to measure.
        repo_dir = Path(HF_HUB_CACHE) / f"models--{repo_id.replace('/', '--')}"
        key = _voice_key(repo_id, revision, path)
        chosen = _VOICE_SNAPSHOTS.get(key) if key is not None else None
        if chosen is None:
            chosen = _OFFLINE_SNAPSHOTS.get((repo_dir, revision, posixpath.dirname(path)))
        if chosen is not None:
            cached = chosen / path
            if cached.exists():
                return cached
        if not hub_constants.HF_HUB_OFFLINE:
            return None
        try:
            return _offline_snapshot(repo_id, revision, path, record=False)
        except OSError:
            return None
    dest = _direct_path(url, graph_url)
    return dest if _is_cached(dest) else None


def file_bytes(*urls: str) -> int:
    """On-disk size of the cached copies of ``urls`` and of their external data.

    A file counts once, also when two URLs name it, or a URL and a graph that
    keeps its weights in it.
    """
    files = set()
    for url in urls:
        graph = _cached_path(url)
        if graph is None:
            continue
        sidecars = []
        if url.split("?")[0].endswith(".onnx"):  # only a graph has external data
            try:
                sidecars = sidecar_urls(url, graph)
            except ValueError:
                pass
        for path in [graph, *(_cached_path(sidecar, graph_url=url) for sidecar in sidecars)]:
            if path is not None:
                files.add(os.path.realpath(path))
    total = 0
    for path in files:
        try:
            total += os.stat(path).st_size
        except OSError:
            continue
    return total
