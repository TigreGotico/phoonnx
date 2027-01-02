"""
ONNX Runtime execution-provider selection.

Every ``InferenceSession`` in phoonnx is created through :func:`make_session`,
so a single provider decision applies to the voice model *and* to every
auxiliary graph it pulls in (vocoders, speaker encoders, text encoders,
diacritizers).

A provider list is resolved from the first of these that yields something:

1. an explicit ``providers=[...]`` argument (the caller controls the order,
   including its own fallbacks);
2. the ``PHOONNX_ONNX_PROVIDERS`` environment variable — a comma-separated
   provider list, or ``auto``;
3. auto-detection — :data:`PREFERRED_PROVIDERS` intersected with what the
   installed ``onnxruntime`` build actually offers.

Requested providers that the installed runtime does not offer are dropped with
a warning, and ``CPUExecutionProvider`` is always appended, so a session never
fails because of the provider list.

GPU providers come from the ONNX Runtime build, not from phoonnx: the default
``onnxruntime`` wheel is CPU-only (plus a few platform providers), ``ROCm``
needs ``onnxruntime-rocm``, ``DirectML`` needs ``onnxruntime-directml``, and
CUDA needs ``onnxruntime-gpu``.

The number of threads a session runs one operator with comes from a
``threads`` argument, then the ``PHOONNX_ORT_THREADS`` environment variable.
Unset, ONNX Runtime selects the count from the cores of the machine, or phoonnx
uses one per CPU that the process may use when that is fewer (a container limit,
a CPU affinity). A voice passes its thread count to every auxiliary graph, as it
does its providers.
"""
import hashlib
import os
import platform
import shutil
import tempfile
import threading
import time
import weakref
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import onnxruntime

from phoonnx._onnx_external import external_data_locations
from phoonnx.util import LOG

#: A provider is either a name or a ``(name, options)`` pair.
ProviderSpec = Union[str, Tuple[str, Dict[str, Any]]]

CPU_PROVIDER = "CPUExecutionProvider"
CUDA_PROVIDER = "CUDAExecutionProvider"
#: The run option that frees the unused blocks of the named memory arenas after the run.
ARENA_SHRINKAGE = "memory.enable_memory_arena_shrinkage"
#: Seconds from one release of a session to its next. A token loop runs its models hundreds of
#: times for a sentence, and a release after each of these runs costs it a quarter of its speed.
RELEASE_INTERVAL = 0.1

#: Environment variable holding a comma-separated provider list, or ``auto``.
PROVIDERS_ENV_VAR = "PHOONNX_ONNX_PROVIDERS"

#: Environment variable holding a directory to cache ORT-optimized graphs in.
#: When set (or a ``cache_dir`` is passed to :func:`make_session`), the
#: optimized model is written once and every subsequent process load reuses
#: it instead of re-running graph optimization from the raw model. Unset by
#: default — behaviour is unchanged unless a caller opts in.
CACHE_DIR_ENV_VAR = "PHOONNX_ORT_CACHE_DIR"

#: Environment variable that turns session sharing off. Set it to ``0``/
#: ``false``/``no`` to make every :func:`make_session` call build its own
#: session. Sharing is the default because a catalog entry is
#: not a model: 646 of the bundled omnivoice voices name the same 3 GB graph
#: and differ only in the engine options applied at synthesis time.
SHARE_SESSIONS_ENV_VAR = "PHOONNX_SHARE_ONNX_SESSIONS"

#: Environment variable holding the number of threads a session runs one graph
#: operator with (``intra_op_num_threads``). ``0`` gives the count of ONNX Runtime.
#: Unset, :func:`default_threads` gives the count.
THREADS_ENV_VAR = "PHOONNX_ORT_THREADS"

#: Environment variable that turns the release of spare GPU memory off. Set it
#: to ``0``/``false``/``no`` before a voice loads, and ONNX Runtime keeps the GPU
#: memory of a run for the next one. See :class:`_CudaSession`.
CUDA_RELEASE_ENV_VAR = "PHOONNX_CUDA_RELEASE_MEMORY"

#: Auto-detection preference order, best first. Only providers the installed
#: runtime reports as available are kept.
PREFERRED_PROVIDERS: List[str] = [
    "CUDAExecutionProvider",  # NVIDIA
    "ROCMExecutionProvider",  # AMD
    "MIGraphXExecutionProvider",  # AMD
    "DmlExecutionProvider",  # DirectML (Windows)
    "CoreMLExecutionProvider",  # Apple
    "OpenVINOExecutionProvider",  # Intel
    CPU_PROVIDER,
]

#: Providers that run a graph on a GPU. On these, the ``auto`` precision keeps
#: the full files, because dynamic int8 graphs are built for CPU kernels.
GPU_PROVIDERS = frozenset({
    "CUDAExecutionProvider",
    "ROCMExecutionProvider",
    "MIGraphXExecutionProvider",
    "DmlExecutionProvider",
    "CoreMLExecutionProvider",
})

#: Default session options per provider, applied when a provider is requested
#: by name only.
PROVIDER_OPTIONS: Dict[str, Dict[str, Any]] = {
    # No arena_extend_strategy: between two releases (see _CudaSession) the tensors of a token
    # loop grow, and with kSameAsRequested a freed block cannot hold the next, larger one. A
    # Magpie sentence then added 890 MiB before a release, against 296 MiB.
    "CUDAExecutionProvider": {"cudnn_conv_algo_search": "HEURISTIC"},
}


def available_providers() -> List[str]:
    """Providers offered by the installed ONNX Runtime build."""
    try:
        return list(onnxruntime.get_available_providers())
    except Exception as err:  # pragma: no cover - defensive, ORT always answers
        LOG.warning(f"could not query onnxruntime providers: {err}")
        return [CPU_PROVIDER]


def _name(provider: ProviderSpec) -> str:
    return provider[0] if isinstance(provider, tuple) else provider


def _with_options(provider: ProviderSpec) -> ProviderSpec:
    """Attach the default options of a provider given by bare name."""
    if isinstance(provider, tuple):
        return provider
    options = PROVIDER_OPTIONS.get(provider)
    return (provider, dict(options)) if options else provider


def _from_env() -> Optional[Sequence[str]]:
    raw = os.environ.get(PROVIDERS_ENV_VAR, "").strip()
    if not raw or raw.lower() == "auto":
        return None
    return [p.strip() for p in raw.split(",") if p.strip()]


def _autodetect() -> List[ProviderSpec]:
    available = available_providers()
    return [_with_options(p) for p in PREFERRED_PROVIDERS if p in available]


def resolve_providers(
        providers: Optional[Sequence[ProviderSpec]] = None,
) -> List[ProviderSpec]:
    """
    Resolve the execution providers to run a session with.

    Parameters:
        providers: Ordered provider list; names or ``(name, options)`` pairs.
            When omitted, ``PHOONNX_ONNX_PROVIDERS`` is consulted and otherwise
            the best available provider is auto-detected.

    Returns:
        A provider list, filtered to what the runtime offers and always ending
        in ``CPUExecutionProvider``.
    """
    if providers is None:
        providers = _from_env()

    if providers is None:
        resolved = _autodetect()
    else:
        available = available_providers()
        resolved = []
        for provider in providers:
            if _name(provider) in available:
                resolved.append(_with_options(provider))
            else:
                LOG.warning(
                    f"'{_name(provider)}' is not available in this onnxruntime "
                    f"build (available: {available}), skipping it. Install the "
                    f"matching onnxruntime package to enable it."
                )

    if not any(_name(p) == CPU_PROVIDER for p in resolved):
        resolved.append(CPU_PROVIDER)

    LOG.debug(f"onnxruntime execution providers: {[_name(p) for p in resolved]}")
    return resolved


def resolve_threads(threads: Optional[Union[int, str]] = None) -> Optional[int]:
    """
    Resolve the intra-op thread count of a session.

    Parameters:
        threads: Threads per graph operator, as a number or its digit string.
            ``0`` asks for ONNX Runtime's default. When omitted,
            ``PHOONNX_ORT_THREADS`` is consulted.

    Returns:
        The thread count, ``0`` for ONNX Runtime's default of one thread per
        core, or ``None`` when neither the argument nor the environment sets it.

    Raises:
        ValueError: *threads* is not a whole number of zero or more. A
            ``PHOONNX_ORT_THREADS`` value that is not one logs a warning and
            gives ``None``.
    """
    if threads is None:
        raw = os.environ.get(THREADS_ENV_VAR, "").strip()
        if not raw:
            return None
        try:
            return resolve_threads(raw)
        except ValueError:
            LOG.warning(f"{THREADS_ENV_VAR}={raw!r} is not a whole number of zero or more; "
                        "it is ignored")
            return None
    if isinstance(threads, bool) or not str(threads).strip().isdigit():
        raise ValueError(f"threads must be a whole number of zero or more, got {threads!r}")
    return int(threads)


#: Where Linux lists the cores and the CPU feature flags.
_CPUINFO = "/proc/cpuinfo"

#: Where Linux gives the cgroups of this process, and the folders they are mounted on.
_PROC_CGROUP = "/proc/self/cgroup"
_PROC_MOUNTS = "/proc/self/mountinfo"


def _lines(path: str) -> List[str]:
    """The lines of a system file, or none when it cannot be read."""
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            return handle.read().splitlines()
    except OSError:
        return []


def _cgroup_folders() -> List[str]:
    """The folders of the process's CPU cgroup and of every group above it, v2 and v1."""
    member = {}
    for line in _lines(_PROC_CGROUP):  # "0::/path" for v2, "4:cpu,cpuacct:/path" for v1
        _, _, rest = line.partition(":")
        controllers, _, path = rest.partition(":")
        if not controllers:
            member["cgroup2"] = path
        elif "cpu" in controllers.split(","):
            member["cgroup"] = path
    folders = []
    for line in _lines(_PROC_MOUNTS):  # "... ROOT FOLDER options - TYPE source super-options"
        left, _, right = line.partition(" - ")
        fields, kind = left.split(), right.split()
        if len(fields) < 5 or len(kind) < 3 or kind[0] not in member:
            continue
        if kind[0] == "cgroup" and "cpu" not in kind[2].split(","):
            continue
        root, folder, path = fields[3].rstrip("/"), fields[4], member[kind[0]].rstrip("/")
        # A container often sees its own group as the root of the mount.
        inside = path[len(root):] if (path + "/").startswith(root + "/") else ""
        parts = [part for part in inside.split("/") if part]
        if ".." not in parts:
            folders += [os.path.join(folder, *parts[:n]) for n in range(len(parts), -1, -1)]
    return folders


def _cgroup_cpus() -> Optional[float]:
    """The CPUs that the tightest limit above the process gives it, or ``None`` without a limit."""
    limits = []
    for folder in _cgroup_folders():
        words = " ".join(_lines(os.path.join(folder, "cpu.max")) or
                         _lines(os.path.join(folder, "cpu.cfs_quota_us")) +
                         _lines(os.path.join(folder, "cpu.cfs_period_us"))).split()
        try:
            quota, period = (int(word) for word in words)
        except ValueError:  # "max", no such file, or an unknown format
            continue
        if quota > 0 and period > 0:
            limits.append(quota / period)
    return min(limits, default=None)


def usable_cpus() -> int:
    """How many CPUs this process may keep busy: its affinity and its container's limit.

    A limit of 2.5 CPUs gives 2: a third thread would spend its time waiting for the others.
    """
    try:
        count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):  # not Linux
        count = os.cpu_count() or 1
    limit = _cgroup_cpus()
    return max(1, count if limit is None else min(count, int(limit)))


def _physical_cores() -> int:
    """The cores of the machine, without their second hardware threads.

    ONNX Runtime can start more threads than this by itself, one for each CPU that the
    machine shows: 1.32.0 started 24 threads on 12 cores, and ignored an affinity mask.
    """
    cores, package = set(), ""
    try:
        with open(_CPUINFO, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                name, _, value = line.partition(":")
                if name.strip() == "physical id":
                    package = value.strip()
                elif name.strip() == "core id":
                    cores.add((package, value.strip()))
    except OSError:
        pass
    return len(cores) or os.cpu_count() or 1


def default_threads() -> Optional[int]:
    """The thread count when nothing sets one: ``None`` leaves it to ONNX Runtime.

    ONNX Runtime counts the cores of the machine, also in a container that may use two of
    them. Its threads spin while they wait, so they use up the container's share and the
    process is stopped for the rest of each period: with a limit of 2 CPUs on 16 cores, a
    small voice took 2.0 s for a sentence that 2 threads read in 0.08 s.
    """
    usable = usable_cpus()
    return usable if usable < _physical_cores() else None


def uses_gpu(providers: Sequence[ProviderSpec]) -> bool:
    """Whether a resolved provider list holds a GPU provider."""
    return any(_name(p) in GPU_PROVIDERS for p in providers)


def _cpu_identity() -> str:
    """Machine type and CPU feature flags, for the optimized-graph cache key.

    onnxruntime may fuse operators for the instruction sets of the CPU that
    optimized the graph, so a copy built on one machine must not be served to
    another. Linux gives the flags in ``/proc/cpuinfo``; elsewhere the
    processor name from ``platform`` stands in for them.
    """
    flags = ""
    try:
        with open(_CPUINFO, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if line.startswith(("flags", "Features")):
                    flags = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return f"{platform.machine()}|{flags or platform.processor()}"


def _cache_key_path(
        model_path: Any,
        resolved_providers: Sequence[ProviderSpec],
        cache_dir: Union[str, Path],
) -> Path:
    """Deterministic cache-file path for a (model, provider list) pair.

    The key is cheap to compute (path, size and mtime of the graph and of each
    external-weights sidecar, no file hashing) but changes whenever one of
    those files, the onnxruntime build, the provider list or the CPU changes,
    so a stale cache is never served silently.
    """
    stat = os.stat(model_path)
    provider_key = ",".join(repr(p) for p in resolved_providers)
    sidecars = []
    for sidecar in _external_data_paths(str(model_path), os.path.realpath(str(model_path))):
        sidecar_stat = os.stat(sidecar)
        sidecars.append(
            f"{os.path.basename(sidecar)}:{sidecar_stat.st_size}:{sidecar_stat.st_mtime_ns}")
    raw = (
        f"{os.path.abspath(str(model_path))}|{stat.st_size}|{stat.st_mtime_ns}|"
        f"{','.join(sidecars)}|{onnxruntime.__version__}|{provider_key}|{_cpu_identity()}"
    )
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return Path(cache_dir) / f"{digest}.ort_optimized.onnx"


def _warn_on_provider_fallback(
        requested: Sequence[ProviderSpec],
        session: onnxruntime.InferenceSession,
) -> None:
    """Warn when the first requested provider silently fell back to another.

    onnxruntime does not raise when a provider fails to initialize (e.g. a
    CUDA build advertising ``CUDAExecutionProvider`` while missing a shared
    library like ``libcublasLt``); it just falls back to the next provider
    in the list with no log line. This surfaces that so a "GPU" run that is
    actually running on CPU is not mistaken for one that is not.
    """
    if not requested:
        return
    try:
        actual = list(session.get_providers())
    except Exception:  # pragma: no cover - defensive, ORT always answers
        return
    requested_first = _name(requested[0])
    if requested_first not in actual:
        LOG.warning(
            f"requested onnxruntime provider '{requested_first}' is not "
            f"active for this session; falling back to "
            f"'{actual[0] if actual else 'unknown'}' (active providers: {actual})"
        )


#: Live shared sessions, keyed by what makes two of them interchangeable.
#: Values are weak, so a session disappears from here the moment nothing is
#: using it any more; the store never keeps a graph alive by itself and needs
#: no release call that a failing request could skip.
_SHARED_SESSIONS: "weakref.WeakValueDictionary[tuple, onnxruntime.InferenceSession]" = \
    weakref.WeakValueDictionary()
#: Guards ``_SHARED_SESSIONS`` and the per-key build locks below.
_SHARED_LOCK = threading.Lock()
#: One lock per key, so two threads asking for the same model build it once
#: while two threads asking for different models still load in parallel.
#: Keyed by model, not by voice, so this stays as small as the catalog's set
#: of distinct graphs.
_BUILD_LOCKS: Dict[tuple, threading.Lock] = {}


def _switched_on(variable: str) -> bool:
    """Whether the environment variable *variable* leaves its feature on (the default)."""
    return os.environ.get(variable, "").strip().lower() not in ("0", "false", "no", "off")


def _sharing_enabled() -> bool:
    """Whether identical sessions may be shared (the default)."""
    return _switched_on(SHARE_SESSIONS_ENV_VAR)


def _external_data_paths(*model_paths: str) -> List[str]:
    """Paths of the external-weights sidecars of a graph, sorted, or ``[]``.

    Sidecars are ``<model>_data``, ``<model>.data``, the gapless series
    ``<model>_data_1``, ``_2``, ... and the files the graph names in its
    ``external_data`` entries. The paths are candidate locations of one graph,
    tried in order: a hub snapshot symlink has its sidecars beside it, the blob
    it resolves to has none. The first location with any sidecar wins, as in
    onnxruntime.
    """
    try:
        named = external_data_locations(model_paths[0]) if model_paths else []
    except (OSError, ValueError):
        named = []
    for model_path in model_paths:
        folder = os.path.dirname(model_path)
        found = [candidate
                 for candidate in (f"{model_path}_data", f"{model_path}.data",
                                   *(os.path.join(folder, name) for name in named))
                 if os.path.isfile(candidate)]
        number = 1
        while os.path.isfile(f"{model_path}_data_{number}"):
            found.append(f"{model_path}_data_{number}")
            number += 1
        if found:
            return sorted(set(found))
    return []


def session_key(model_path: Any,
                resolved: Sequence[ProviderSpec],
                cache_dir: Optional[Union[str, Path]],
                threads: Optional[int] = None) -> tuple:
    """Identity of a session: two calls with the same key are interchangeable.

    The model file is identified by its resolved real path plus its size,
    modification time and inode, so a voice that reaches the same cached artifact
    through a different symlink or a non-normalized path shares one session,
    while a file that was replaced on disk gets a new one rather than a stale
    session over weights that are no longer there. A graph with external
    weights keeps those weights in sidecar files that the graph's own stat does
    not track, so each sidecar's name, size, mtime and inode are folded in too:
    a stable stub graph pointing at swapped-out weights would otherwise keep
    serving the old session.
    """
    try:
        resolved_path = os.path.realpath(str(model_path))
    except OSError:  # pragma: no cover - realpath practically never raises
        resolved_path = str(model_path)
    try:
        stat = os.stat(resolved_path)
        version = (stat.st_size, stat.st_mtime_ns, stat.st_ino)
    except OSError:
        version = ()
    for sidecar in _external_data_paths(str(model_path), resolved_path):
        try:
            sidecar_stat = os.stat(sidecar)
        except OSError:
            continue
        version = version + (os.path.basename(sidecar), sidecar_stat.st_size,
                             sidecar_stat.st_mtime_ns, sidecar_stat.st_ino)
    return (resolved_path, version, repr(list(resolved)), str(cache_dir or ""), threads)


def shared_sessions() -> Dict[tuple, onnxruntime.InferenceSession]:
    """The sessions that are alive right now, for tests and diagnostics."""
    with _SHARED_LOCK:
        return dict(_SHARED_SESSIONS)


def make_session(
        model_path: Any,
        providers: Optional[Sequence[ProviderSpec]] = None,
        sess_options: Optional[onnxruntime.SessionOptions] = None,
        cache_dir: Optional[Union[str, Path]] = None,
        threads: Optional[int] = None,
) -> onnxruntime.InferenceSession:
    """
    Return an ``InferenceSession`` on the resolved execution providers,
    reusing the one already loaded for this model when there is one.

    An ONNX Runtime session is thread-safe to run and holds the weights, which
    is nearly all of the memory a voice costs. Voices that name the same graph
    therefore share one session rather than each loading their own copy; what
    differs between them (the engine options, the language, the tokenizer)
    lives in the voice, not in the session. Sharing only ever happens between
    calls that would have produced identical sessions — same file, same
    providers, same optimized-graph cache, same thread count, and default
    session options. Pass an explicit ``sess_options`` (or set
    ``PHOONNX_SHARE_ONNX_SESSIONS=0``) to get a private session.

    Parameters:
        cache_dir: Directory to cache the ORT-optimized graph in. When given
            (or ``PHOONNX_ORT_CACHE_DIR`` is set), the optimized model is
            written to a deterministic file the first time and every later
            session for the same model/provider list is created directly
            from that pre-optimized file with graph optimization disabled,
            skipping the optimization pass. A stale or corrupt cache file
            is deleted and the session falls back to a normal load. Default
            (no env var, no argument): unchanged behaviour.
        threads: Threads per graph operator (``intra_op_num_threads``), as
            :func:`resolve_threads` reads it. An explicit ``sess_options``
            keeps its own thread settings.
    """
    resolved = resolve_providers(providers)
    threads = resolve_threads(threads)
    if threads is None:
        threads = default_threads()
    cache_dir = cache_dir if cache_dir is not None else os.environ.get(CACHE_DIR_ENV_VAR)

    if sess_options is not None or not _sharing_enabled():
        return _build_session(model_path, resolved, sess_options or _thread_options(threads), cache_dir)

    key = session_key(model_path, resolved, cache_dir, threads or None)
    with _SHARED_LOCK:
        session = _SHARED_SESSIONS.get(key)
        if session is not None:
            LOG.debug(f"reusing the loaded onnx session for '{model_path}'")
            return session
        build_lock = _BUILD_LOCKS.setdefault(key, threading.Lock())

    # Built outside the store lock: a cold load of a multi-gigabyte graph takes
    # seconds to minutes, and every other model would wait behind it. The
    # per-key lock still makes two callers for the same model load it once.
    with build_lock:
        with _SHARED_LOCK:
            session = _SHARED_SESSIONS.get(key)
        if session is not None:
            return session
        session = _build_session(model_path, resolved, _thread_options(threads), cache_dir)
        with _SHARED_LOCK:
            _SHARED_SESSIONS[key] = session
            # The lock has done its job once the session it guarded is
            # built and published; keeping it around forever would grow
            # _BUILD_LOCKS by one entry per (path, size, mtime, providers,
            # cache_dir) ever seen, including stale keys from models that
            # were since replaced on disk. Drop it only if nothing raced in
            # and replaced it with a lock of its own.
            if _BUILD_LOCKS.get(key) is build_lock:
                del _BUILD_LOCKS[key]
        return session


def _thread_options(threads: Optional[int]) -> Optional[onnxruntime.SessionOptions]:
    """Session options that run each operator on *threads* threads, or ``None`` for the defaults."""
    if not threads:
        return None
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    return options


class _CudaSession(onnxruntime.InferenceSession):
    """A session on CUDA that gives its spare GPU memory back after a run.

    ONNX Runtime keeps the GPU memory of a run for the next one. Every sentence has its own
    length, so every run asks for other sizes, and the memory a session holds only grows: a
    server that reads a few hundred short sentences can hold several times what its voices
    need, until another program, or its own next sentence, finds the GPU full. The option
    :data:`ARENA_SHRINKAGE` frees the blocks that no tensor uses at the end of a run. Runs that
    follow each other within :data:`RELEASE_INTERVAL` share one release. A caller that passes
    its own run options keeps them as they are.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Load the model, and prepare the run options of its CUDA device."""
        self._release_options: Optional[onnxruntime.RunOptions] = None
        self._released_at = float("-inf")
        super().__init__(*args, **kwargs)
        self._point_release_options()

    def set_providers(self, providers: Optional[Sequence[ProviderSpec]] = None,
                      provider_options: Optional[Sequence[Dict[Any, Any]]] = None) -> None:
        """Change the providers, and free the memory of the new CUDA device only, if there is one."""
        super().set_providers(providers, provider_options)
        self._point_release_options()

    def _point_release_options(self) -> None:
        """Make the run options name the arena of the active CUDA device, or no arena.

        ONNX Runtime refuses a run that names a device with no arena: a session that left CUDA,
        or one whose memory comes from an allocator of the caller. When a CUDA run fails, ONNX
        Runtime moves the session to the CPU and runs again with the same options object, so
        this object is changed in place. An empty value turns the option off.
        """
        cuda = self.get_provider_options().get(CUDA_PROVIDER)
        has_arena = cuda is not None and str(cuda.get("gpu_external_alloc") or "0") == "0"
        if has_arena and self._release_options is None:
            self._release_options = onnxruntime.RunOptions()
        if self._release_options is not None:
            self._release_options.add_run_config_entry(
                ARENA_SHRINKAGE, f"gpu:{cuda.get('device_id', 0)}" if has_arena else "")

    def run(self, output_names: Optional[Sequence[str]], input_feed: Dict[str, Any],
            run_options: Optional[onnxruntime.RunOptions] = None) -> List[Any]:
        """Run the model, then free the unused GPU memory, if the last release is not recent."""
        if (run_options is not None or self._release_options is None
                or (now := time.monotonic()) - self._released_at < RELEASE_INTERVAL):
            return super().run(output_names, input_feed, run_options)
        self._released_at = now
        return super().run(output_names, input_feed, self._release_options)


def _session_class(resolved: Sequence[ProviderSpec]) -> type:
    """The session class for a resolved provider list, with :data:`CUDA_RELEASE_ENV_VAR` applied."""
    on_cuda = any(_name(p) == CUDA_PROVIDER for p in resolved)
    return _CudaSession if on_cuda and _switched_on(CUDA_RELEASE_ENV_VAR) else onnxruntime.InferenceSession


def _build_session(
        model_path: Any,
        resolved: Sequence[ProviderSpec],
        sess_options: Optional[onnxruntime.SessionOptions],
        cache_dir: Optional[Union[str, Path]],
) -> onnxruntime.InferenceSession:
    """Load a fresh session; see :func:`make_session` for the sharing."""
    session_class = _session_class(resolved)
    if not cache_dir:
        session = session_class(
            str(model_path),
            sess_options=sess_options or onnxruntime.SessionOptions(),
            providers=resolved,
        )
        _warn_on_provider_fallback(resolved, session)
        return session

    os.makedirs(cache_dir, exist_ok=True)
    cache_path = _cache_key_path(model_path, resolved, cache_dir)

    if cache_path.is_file():
        try:
            cached_options = sess_options or onnxruntime.SessionOptions()
            cached_options.graph_optimization_level = (
                onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
            )
            session = session_class(
                str(cache_path), sess_options=cached_options, providers=resolved,
            )
            _warn_on_provider_fallback(resolved, session)
            return session
        except Exception as err:
            LOG.warning(
                f"cached optimized model '{cache_path}' failed to load "
                f"({err}); removing it and rebuilding from '{model_path}'"
            )
            try:
                cache_path.unlink()
            except OSError:
                pass

    # onnxruntime writes the copy and its weights file into a private folder,
    # and each is renamed into place once complete, the graph last: a reader
    # sees the graph only when its weights are already there. The weights go
    # to a file beside the copy, so the copy does not name the original's
    # sidecars by a path relative to a folder they are not in.
    staging = tempfile.mkdtemp(prefix=".staging-", dir=cache_dir)
    try:
        staged_graph = os.path.join(staging, cache_path.name)
        staged_weights = f"{staged_graph}.data"
        build_options = sess_options or onnxruntime.SessionOptions()
        build_options.optimized_model_filepath = staged_graph
        build_options.add_session_config_entry(
            "session.optimized_model_external_initializers_file_name",
            os.path.basename(staged_weights))
        session = session_class(
            str(model_path), sess_options=build_options, providers=resolved,
        )
        if os.path.isfile(staged_weights):
            os.replace(staged_weights, f"{cache_path}.data")
        if os.path.isfile(staged_graph):
            os.replace(staged_graph, cache_path)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    _warn_on_provider_fallback(resolved, session)
    return session
