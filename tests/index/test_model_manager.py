import hashlib
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

import onnxruntime
import requests

from json_database import JsonStorage
from huggingface_hub.errors import (EntryNotFoundError, HfHubHTTPError, RemoteEntryNotFoundError,
                                    LocalEntryNotFoundError)

from phoonnx import downloads
from phoonnx.downloads import _direct_dir, _hf_fetch
from phoonnx.model_manager import TTSModelInfo, TTSModelManager
from phoonnx.config import Engine, PhonemeType, Alphabet

HUB = "https://huggingface.co/an-org/a-repo/resolve/main"


def _mock_response(status_code=200, json_data=None, content=b"", text=""):
    resp = MagicMock()
    resp.status_code = status_code
    resp.content = content
    resp.text = text
    resp.iter_content.return_value = [content] if content else []
    resp.headers = {}
    if json_data is not None:
        resp.json.return_value = json_data
    else:
        resp.json.side_effect = ValueError("No JSON")
    if status_code >= 400:
        # requests attaches the response to the error; the sidecar handler
        # reads its status to tell "absent" from "failed"
        resp.raise_for_status.side_effect = requests.exceptions.HTTPError(
            f"{status_code} error", response=resp)
    else:
        resp.raise_for_status.return_value = None
    return resp


def _hub_500():
    """The hub client wraps a server error, keeping the response on it."""
    return HfHubHTTPError("500 Server Error", response=MagicMock(status_code=500))


class FakeHub:
    """A stand-in for ``huggingface_hub.hf_hub_download``.

    It copies the real cache layout, which is the whole point of this change:
    content-addressed blobs in one flat directory, and a snapshot directory of
    links named after the files in the repo. onnxruntime resolves an
    external-data reference against the directory the graph itself resolves to,
    so a fixture that puts every file in one plain directory would pass for
    layouts the real cache rejects.
    """

    def __init__(self, root: Path, files=None):
        self.root = root
        self.files = dict(files or {})   # "path/in/repo" -> bytes
        self.downloads = []              # every call, in order
        self.errors = {}                 # "path/in/repo" -> exception to raise

    def __call__(self, repo_id, filename, revision, **kwargs):
        self.downloads.append((repo_id, filename, revision))
        if filename in self.errors:
            raise self.errors[filename]
        if filename not in self.files:
            raise EntryNotFoundError(f"404 for {filename}")
        data = self.files[filename]
        blobs = self.root / repo_id / "blobs"
        blobs.mkdir(parents=True, exist_ok=True)
        blob = blobs / hashlib.sha256(data).hexdigest()
        if not blob.exists():
            blob.write_bytes(data)
        link = self.root / repo_id / "snapshots" / revision / filename
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.is_symlink():
            os.symlink(blob, link)
        return str(link)

    def stage(self, url: str, content) -> None:
        """Publish ``content`` at ``url`` on this fake hub."""
        if isinstance(content, (dict, list)):
            content = json.dumps(content).encode("utf-8")
        elif isinstance(content, str):
            content = content.encode("utf-8")
        self.files[url.split("/resolve/")[-1].split("/", 1)[-1]
                   if "/resolve/" in url
                   else url.split("/raw/")[-1].split("/", 1)[-1]] = content

    @property
    def unique_downloads(self):
        return set(self.downloads)


class HubTestCase(unittest.TestCase):
    """Every artifact comes from the hub cache, and nothing is copied out of it.

    A voice directory owned by phoonnx no longer exists, so these tests assert
    on what the hub returns and on what reaches onnxruntime — not on files in a
    directory phoonnx manages.
    """

    def setUp(self):
        self._hubdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._hubdir.cleanup)
        self.hub_root = Path(self._hubdir.name)
        self.hub = FakeHub(self.hub_root)
        patcher = patch("phoonnx.downloads.hf_hub_download", self.hub)
        self.addCleanup(patcher.stop)
        patcher.start()
        # a non-hub download must not land in the developer's real cache
        self._directdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._directdir.cleanup)
        dpatch = patch("phoonnx.downloads.HF_HUB_CACHE", self._directdir.name)
        self.addCleanup(dpatch.stop)
        dpatch.start()

    def make_info(self, **kwargs):
        defaults = dict(voice_id="test/voice", lang="en-US",
                        model_url=f"{HUB}/model.onnx")
        defaults.update(kwargs)
        return TTSModelInfo(**defaults)

    def stream(self, bodies):
        """Patch ``requests.get`` to serve ``{url_suffix: response}``."""
        def side_effect(url, timeout=None, stream=None):
            for suffix, resp in bodies.items():
                if url.endswith(suffix):
                    cm = MagicMock()
                    cm.__enter__.return_value = resp
                    return cm
            raise AssertionError(f"unexpected request for {url}")
        return patch("phoonnx.downloads.requests.get", side_effect=side_effect)


class TestArtifactsComeFromTheHub(HubTestCase):
    def test_the_graph_path_is_the_hub_s_own(self):
        self.hub.stage(f"{HUB}/model.onnx", b"onnxdata")
        info = self.make_info()
        path = info.download_model()
        self.assertEqual(path.read_bytes(), b"onnxdata")
        self.assertTrue(str(path).startswith(str(self.hub_root)),
                        f"{path} is not in the shared cache")

    def test_nothing_is_copied_into_a_phoonnx_directory(self):
        """The voice cache phoonnx used to own is gone. ``voice_path`` answers
        with the directory the hub keeps the graph in."""
        self.hub.stage(f"{HUB}/model.onnx", b"onnxdata")
        info = self.make_info()
        self.assertEqual(info.voice_path, info.download_model().parent)
        self.assertTrue(str(info.voice_path).startswith(str(self.hub_root)))

    def test_two_voices_naming_one_model_share_one_file(self):
        self.hub.stage(f"{HUB}/model.onnx", b"onnxdata")
        url = f"{HUB}/model.onnx"
        a = self.make_info(voice_id="org/first", model_url=url).download_model()
        b = self.make_info(voice_id="org/second", model_url=url).download_model()
        self.assertEqual(a, b, "both voices resolve to the one cached file")
        self.assertEqual(len({os.path.realpath(p) for p in
                              self.hub_root.rglob("model.onnx")}), 1,
                         "one physical copy in the cache")

    def test_raw_urls_are_served_by_the_hub_too(self):
        """``/raw/<rev>/`` serves the same bytes as ``/resolve/<rev>/``, so it
        must not be pushed onto the private download path."""
        self.hub.files["tokens.txt"] = b"a\nb\n"
        info = self.make_info(
            tokens_url="https://huggingface.co/an-org/a-repo/raw/main/tokens.txt")
        with patch("phoonnx.downloads.requests.get") as mock_get:
            self.assertEqual(info.download_tokens_txt(), "a\nb\n")
        mock_get.assert_not_called()
        self.assertEqual(self.hub.downloads,
                         [("an-org/a-repo", "tokens.txt", "main")])

    def test_json_artifacts_are_read_from_the_cache(self):
        self.hub.stage(f"{HUB}/config.json", {"sample_rate": 22050})
        self.hub.stage(f"{HUB}/vocab.json", {"a": 1})
        self.hub.stage(f"{HUB}/tokenizer_config.json", {"unk_token": "<unk>"})
        info = self.make_info(config_url=f"{HUB}/config.json",
                              vocab_url=f"{HUB}/vocab.json",
                              tokenizer_config_url=f"{HUB}/tokenizer_config.json")
        with patch("phoonnx.downloads.requests.get") as mock_get:
            self.assertEqual(info.download_config(), {"sample_rate": 22050})
            self.assertEqual(info.download_vocab(), {"a": 1})
            self.assertEqual(info.download_tokenizer_config(),
                             {"unk_token": "<unk>"})
        mock_get.assert_not_called()

    def test_a_vocab_shipped_in_the_index_entry_is_used_as_is(self):
        """``vocab_override`` carries the vocabulary inside the catalog entry;
        there is nothing to download."""
        info = self.make_info(vocab_override={"x": 3})
        self.assertEqual(info.download_vocab(), {"x": 3})
        self.assertEqual(self.hub.downloads, [])

    def test_a_missing_graph_propagates(self):
        info = self.make_info()
        with self.assertRaises(EntryNotFoundError):
            info.download_model()

    def test_hub_failure_on_the_primary_graph_propagates(self):
        self.hub.errors["model.onnx"] = _hub_500()
        with self.assertRaises(HfHubHTTPError):
            self.make_info().download_model()

    def test_aux_and_auxiliary_graphs_resolve(self):
        for name in ("speech_encoder.onnx", "embed_tokens.onnx",
                     "conditional_decoder.onnx", "extra.onnx", "speaker.bin"):
            self.hub.stage(f"{HUB}/{name}", b"payload-" + name.encode())
        self.hub.stage(f"{HUB}/model.onnx", b"onnxdata")
        info = self.make_info(
            aux_model_urls={"extra_path": f"{HUB}/extra.onnx",
                            "speaker_path": f"{HUB}/speaker.bin"},
            speech_encoder_url=f"{HUB}/speech_encoder.onnx",
            embed_tokens_url=f"{HUB}/embed_tokens.onnx",
            conditional_decoder_url=f"{HUB}/conditional_decoder.onnx")
        params = info.engine_params()
        for key in ("extra_path", "speaker_path", "speech_encoder_path",
                    "embed_tokens_path", "conditional_decoder_path"):
            self.assertTrue(str(params[key]).startswith(str(self.hub_root)),
                            f"{key} left the cache: {params[key]}")


class TestNonHubVoices(HubTestCase):
    """Self-hosted and mirrored voices are rare but legitimate. They lose the
    deduplication, not the ability to load."""

    URL = "https://mirror.example.org/v/model.onnx"

    def test_a_non_hub_url_is_downloaded_not_dropped(self):
        with self.stream({"model.onnx_data": _mock_response(404),
                          "model.onnx": _mock_response(200, content=b"selfhosted")}), \
                patch("phoonnx.downloads.LOG") as mock_log:
            path = self.make_info(model_url=self.URL).download_model()
        self.assertIsNotNone(path, "a non-hub voice must not resolve to None")
        self.assertEqual(path.read_bytes(), b"selfhosted")
        self.assertTrue(mock_log.warning.called,
                        "the private copy must be announced")
        self.assertEqual(self.hub.downloads, [], "the hub was never asked")

    def test_the_graph_and_its_sidecar_share_one_directory(self):
        """The reason a private download still needs a directory of its own:
        onnxruntime resolves the sidecar against the graph's directory."""
        with self.stream({"model.onnx_data": _mock_response(200, content=b"weights"),
                          "model.onnx": _mock_response(200, content=b"graph")}):
            path = self.make_info(model_url=self.URL).download_model()
        self.assertEqual((path.parent / "model.onnx_data").read_bytes(), b"weights")
        self.assertEqual(path.parent, _direct_dir(self.URL))

    def test_files_published_together_land_together(self):
        self.assertEqual(_direct_dir("https://m.example/v/model.onnx"),
                         _direct_dir("https://m.example/v/vocab.json"))
        self.assertNotEqual(_direct_dir("https://m.example/v/model.onnx"),
                            _direct_dir("https://m.example/w/model.onnx"))

    def test_a_second_call_does_not_download_again(self):
        bodies = {"model.onnx_data": _mock_response(404),
                  "model.onnx": _mock_response(200, content=b"selfhosted")}
        info = self.make_info(model_url=self.URL)
        with self.stream(bodies) as mock_get:
            info.download_model()
            first = mock_get.call_count
            info.download_model()
        self.assertEqual(mock_get.call_count, first + 1,
                         "only the sidecar is re-probed, the graph is cached")

    def test_a_compressed_download_is_not_mistaken_for_truncated(self):
        """A gzipped response is complete even though it is shorter on the wire.

        ``Content-Length`` counts the compressed bytes while the stream yields
        the decoded body, so comparing them rejects a download that arrived
        perfectly intact. Transfer compression is the server's choice, not
        ours, so this is a voice that simply refuses to install.
        """
        body = b"a decoded body that is longer than its compressed length"
        resp = _mock_response(200, content=body)
        resp.headers = {"Content-Length": "12", "Content-Encoding": "gzip"}
        with self.stream({"model.onnx_data": _mock_response(404),
                          "model.onnx": resp}):
            path = self.make_info(model_url=self.URL).download_model()
        self.assertEqual(path.read_bytes(), body)

    def test_identity_encoding_still_catches_truncation(self):
        # The exemption above must not become a way to skip the size check.
        resp = _mock_response(200, content=b"partial")
        resp.headers = {"Content-Length": "999", "Content-Encoding": "identity"}
        with self.stream({"model.onnx_data": _mock_response(404),
                          "model.onnx": resp}):
            with self.assertRaises(IOError):
                self.make_info(model_url=self.URL).download_model()

    def test_a_truncated_download_is_not_left_behind(self):
        resp = _mock_response(200, content=b"partial")
        resp.headers = {"Content-Length": "999"}
        with self.stream({"model.onnx_data": _mock_response(404),
                          "model.onnx": resp}):
            with self.assertRaises(IOError):
                self.make_info(model_url=self.URL).download_model()
        self.assertFalse((_direct_dir(self.URL) / "model.onnx").exists())


class TestNonHubExternalData(HubTestCase):
    """A self-hosted graph reads its external data from beside it, by the literal name."""

    URL = "https://mirror.example.org/v/model.onnx"

    def _load(self, locations, served):
        """Serve the graph and each named file at ``served[location]``, load and run it."""
        import numpy as np
        graph, files, expected = _external_data_graph(locations)
        bodies = {"/v/model.onnx": _mock_response(200, content=graph)}
        for location, data in files.items():
            bodies[served[location]] = _mock_response(200, content=data)
        requested = []
        with self.stream(bodies) as mock_get:
            path = self.make_info(model_url=self.URL).download_model()
            requested = [call.args[0] for call in mock_get.call_args_list]
        session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        got = session.run(None, {"X": np.zeros(4, dtype=np.float32)})[0]
        self.assertEqual(got.tolist(), expected.tolist())
        return path, requested

    def test_a_data_file_in_a_subfolder_lands_beside_the_graph(self):
        path, _ = self._load(["weights/w.bin", "./x.bin"],
                             {"weights/w.bin": "/v/weights/w.bin", "./x.bin": "/v/./x.bin"})
        self.assertTrue((path.parent / "weights" / "w.bin").is_file())

    def test_disk_size_counts_the_data_files_in_their_subfolder(self):
        path, _ = self._load(["weights/w.bin", "w%41.bin"],
                             {"weights/w.bin": "/v/weights/w.bin", "w%41.bin": "/v/w%2541.bin"})
        expected = sum(f.stat().st_size for f in path.parent.rglob("*") if f.is_file())
        self.assertEqual(self.make_info(model_url=self.URL).disk_size(), expected)

    def test_a_name_with_url_syntax_is_requested_by_its_literal_name(self):
        path, requested = self._load(
            ["w%41.bin", "w#1.bin", "%2e%2e/x.bin"],
            {"w%41.bin": "/v/w%2541.bin", "w#1.bin": "/v/w%231.bin",
             "%2e%2e/x.bin": "/v/%252e%252e/x.bin"})
        self.assertIn("https://mirror.example.org/v/%252e%252e/x.bin", requested)
        self.assertTrue((path.parent / "w%41.bin").is_file())
        self.assertTrue((path.parent / "%2e%2e" / "x.bin").is_file())


class TestMetadataTimeout(unittest.TestCase):
    """The metadata lookup must give up long before the body budget.

    ``hf_hub_download`` asks the hub about the file before fetching it. If that
    call inherits the body timeout, a blackholed network stalls the caller for
    the whole budget before the download it blocks has even begun — and the
    request in front of it has usually timed out by then anyway.
    """

    def test_metadata_lookup_does_not_inherit_the_body_timeout(self):
        seen = {}

        def fake(**kwargs):
            seen.update(kwargs)
            return "/tmp/x"

        with patch.object(downloads, "hf_hub_download", side_effect=fake):
            downloads._hf_fetch(f"{HUB}/model.onnx",
                         timeout=120)
        self.assertLessEqual(seen["etag_timeout"], 30,
                             "a metadata call must not wait out the body timeout")


class TestSidecarUrlKeepsTheQuery(HubTestCase):
    """A query on the model URL must not swallow the sidecar suffix.

    HuggingFace's own download links carry ``?download=true``, so this is the
    URL form an index entry most easily picks up. Appending ``_data`` to the
    whole string puts the suffix inside the query, which the hub ignores — the
    request returns the graph again, the "no sidecar" branch is never entered,
    and onnxruntime is handed a graph whose weights are missing.
    """

    def test_the_suffix_goes_on_the_path_not_the_query(self):
        from phoonnx.downloads import _sidecar_url
        self.assertEqual(_sidecar_url(f"{HUB}/model.onnx?download=true"),
                         f"{HUB}/model.onnx_data?download=true")
        self.assertEqual(_sidecar_url(f"{HUB}/model.onnx"),
                         f"{HUB}/model.onnx_data")

    def test_a_query_url_still_fetches_the_real_sidecar(self):
        self.hub.stage(f"{HUB}/model.onnx", b"graph")
        self.hub.stage(f"{HUB}/model.onnx_data", b"weights")
        info = self.make_info(model_url=f"{HUB}/model.onnx?download=true")
        path = info.download_model()
        sidecar = path.parent / "model.onnx_data"
        self.assertTrue(sidecar.is_file(),
                        "the sidecar must land beside the graph")
        self.assertEqual(sidecar.read_bytes(), b"weights",
                         "the sidecar must be the weights, not the graph again")


class TestSidecarErrors(HubTestCase):
    """The external-weights sidecar is the biggest file a voice pulls (2.45 GB
    for the omnivoice backbone). "Absent" must stay distinguishable from
    "failed", or a graph loads with its weights missing and synthesizes
    silence."""

    def setUp(self):
        super().setUp()
        self.hub.stage(f"{HUB}/model.onnx", b"onnxdata")
        self.info = self.make_info()

    def test_absent_sidecar_is_tolerated(self):
        # a single-file graph (piper/vits) simply has no <name>.onnx_data
        path = self.info.download_model()
        self.assertTrue(path.is_file())
        self.assertFalse((path.parent / "model.onnx_data").exists())

    def test_offline_with_nothing_cached_is_tolerated(self):
        self.hub.errors["model.onnx_data"] = LocalEntryNotFoundError("offline")
        self.assertTrue(self.info.download_model().is_file())

    def test_a_full_disk_is_not_mistaken_for_an_absent_sidecar(self):
        self.hub.errors["model.onnx_data"] = OSError(28, "No space left on device")
        with self.assertRaises(OSError):
            self.info.download_model()

    def test_a_permission_error_is_not_mistaken_for_an_absent_sidecar(self):
        self.hub.errors["model.onnx_data"] = PermissionError(13, "Permission denied")
        with self.assertRaises(PermissionError):
            self.info.download_model()

    def test_a_server_error_is_not_mistaken_for_an_absent_sidecar(self):
        self.hub.errors["model.onnx_data"] = _hub_500()
        with self.assertRaises(HfHubHTTPError):
            self.info.download_model()

    def test_a_404_on_a_non_hub_sidecar_is_still_tolerated(self):
        url = "https://mirror.example.org/v/model.onnx"
        with self.stream({"model.onnx_data": _mock_response(404),
                          "model.onnx": _mock_response(200, content=b"data")}):
            path = self.make_info(model_url=url).download_model()
        self.assertTrue(path.is_file())
        self.assertFalse((path.parent / "model.onnx_data").exists())

    def test_a_500_on_a_non_hub_sidecar_is_not_tolerated(self):
        url = "https://mirror.example.org/v/model.onnx"
        with self.stream({"model.onnx_data": _mock_response(500),
                          "model.onnx": _mock_response(200, content=b"data")}):
            with self.assertRaises(requests.exceptions.HTTPError):
                self.make_info(model_url=url).download_model()


class TestExternalDataGraphLoads(HubTestCase):
    """An external-data graph must load through onnxruntime, end to end.

    The graph names its weights by a relative path, and onnxruntime refuses to
    follow that reference outside the directory the graph itself resolves to.
    Every other test here stops at "the bytes arrived", which is why a layout
    onnxruntime rejects shipped: a real graph beside a linked sidecar reads as
    complete on disk and fails at load, with

        FAIL : External data path validation failed for initializer: W.
        Error: External data path escapes model directory.

    and every voice built that way answered with HTTP 500. This test loads it.
    """

    def _external_data_model(self):
        """Build a tiny graph whose one initializer lives in a sidecar."""
        import numpy as np
        import onnx
        from onnx import helper, numpy_helper, TensorProto

        build = Path(tempfile.mkdtemp())
        self.addCleanup(
            lambda: __import__("shutil").rmtree(build, ignore_errors=True))
        weight = numpy_helper.from_array(
            np.ones((1024, 16), dtype=np.float32), name="W")
        graph = helper.make_graph(
            [helper.make_node("Add", ["X", "W"], ["Y"])], "g",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1024, 16])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1024, 16])],
            [weight])
        model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 13)])
        # onnxruntime's supported IR version lags behind onnx releases; pin explicitly.
        model.ir_version = 10
        onnx.save(model, str(build / "model.onnx"), save_as_external_data=True,
                  location="model.onnx_data", all_tensors_to_one_file=True,
                  size_threshold=0)
        return ((build / "model.onnx").read_bytes(),
                (build / "model.onnx_data").read_bytes())

    def _stage_external_data_voice(self):
        graph, weights = self._external_data_model()
        self.hub.stage(f"{HUB}/model.onnx", graph)
        self.hub.stage(f"{HUB}/model.onnx_data", weights)
        return self.make_info()

    def test_the_graph_the_engine_is_handed_loads(self):
        info = self._stage_external_data_voice()
        session = onnxruntime.InferenceSession(
            str(info.download_model()), providers=["CPUExecutionProvider"])
        self.assertEqual([i.name for i in session.get_inputs()], ["X"])

    def test_a_copy_outside_the_cache_would_not_load(self):
        """The property under test, stated as its own failure.

        Copying the graph anywhere else — which is what phoonnx used to do —
        leaves the sidecar behind in the cache, and onnxruntime rejects it.

        The rejection is onnxruntime's, and older builds load the escaping
        path without complaint, so this control is skipped there rather than
        failing: it would otherwise report a missing guard in a dependency as
        a fault in phoonnx.
        """
        import shutil
        info = self._stage_external_data_voice()
        cached = info.download_model()
        elsewhere = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(elsewhere, ignore_errors=True))
        shutil.copy2(cached, elsewhere / "model.onnx")
        os.symlink(cached.parent / "model.onnx_data",
                   elsewhere / "model.onnx_data")

        try:
            onnxruntime.InferenceSession(
                str(elsewhere / "model.onnx"),
                providers=["CPUExecutionProvider"])
        except Exception as exc:
            self.assertIn("escapes model directory", str(exc))
        else:
            self.skipTest(
                f"onnxruntime {onnxruntime.__version__} does not enforce "
                "external-data path containment; the control cannot run")

    def test_a_self_hosted_external_data_graph_loads_too(self):
        graph, weights = self._external_data_model()
        url = "https://mirror.example.org/v/model.onnx"
        with self.stream({"model.onnx_data": _mock_response(200, content=weights),
                          "model.onnx": _mock_response(200, content=graph)}):
            path = self.make_info(model_url=url).download_model()
        session = onnxruntime.InferenceSession(
            str(path), providers=["CPUExecutionProvider"])
        self.assertEqual([i.name for i in session.get_inputs()], ["X"])

    def test_load_opens_a_real_session_on_an_external_data_graph(self):
        """``load()`` itself opens the session for a voice with no published
        config.json, so this exercises the whole path with real onnxruntime."""
        info = self._stage_external_data_voice()
        info.engine = Engine.LIBRATTS
        with patch("phoonnx.model_manager.TTSVoice") as voice_cls:
            info.load()
        session = voice_cls.call_args.kwargs["session"]
        self.assertEqual([i.name for i in session.get_inputs()], ["X"])


def _external_data_graph(locations):
    """A graph ``Y = X + W0 + W1 + ...`` whose initializer ``Wi`` lives in the
    file ``locations[i]``, or inside the graph when that is None.

    Returns the graph bytes and ``{location: bytes}`` of the files it names,
    and the expected output for ``X = 0``.
    """
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper, TensorProto
    from onnx.external_data_helper import set_external_data

    files, initializers, nodes, last = {}, [], [], "X"
    for i, location in enumerate(locations):
        tensor = numpy_helper.from_array(np.full(4, i + 1, dtype=np.float32), name=f"W{i}")
        if location is not None:
            offset = len(files.get(location, b""))
            files[location] = files.get(location, b"") + tensor.raw_data
            set_external_data(tensor, location, offset=offset, length=len(tensor.raw_data))
            tensor.ClearField("raw_data")
        initializers.append(tensor)
        out = f"S{i}" if i < len(locations) - 1 else "Y"
        nodes.append(helper.make_node("Add", [last, f"W{i}"], [out]))
        last = out
    graph = helper.make_graph(
        nodes, "g", [helper.make_tensor_value_info("X", TensorProto.FLOAT, [4])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [4])], initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 10
    expected = np.full(4, sum(range(1, len(locations) + 1)), dtype=np.float32)
    return model.SerializeToString(), files, expected


class TestExternalDataNames(HubTestCase):
    """Every file a graph names as external data is fetched beside it.

    Exporters do not agree on the names. A graph whose files are fetched only
    by the ``<graph>_data`` guess fails in onnxruntime with "External data path
    escapes model directory", which hides the real cause: a missing file.
    """

    def _stage(self, graph_name, locations):
        graph, files, expected = _external_data_graph(locations)
        self.hub.stage(f"{HUB}/{graph_name}", graph)
        for location, data in files.items():
            self.hub.stage(f"{HUB}/{location}", data)
        return expected

    def _fetched(self):
        return sorted(filename for _, filename, _ in self.hub.unique_downloads)

    def _run(self, path):
        import numpy as np
        session = onnxruntime.InferenceSession(
            str(path), providers=["CPUExecutionProvider"])
        return session.run(None, {"X": np.zeros(4, dtype=np.float32)})[0]

    def test_a_series_of_data_files_is_fetched(self):
        locations = ["model.onnx_data", "model.onnx_data_1", "model.onnx_data_2",
                     "model.onnx_data_1"]
        expected = self._stage("model.onnx", locations)
        path = self.make_info().download_model()
        self.assertEqual(self._fetched(),
                         ["model.onnx", "model.onnx_data", "model.onnx_data_1",
                          "model.onnx_data_2"])
        self.assertEqual(self._run(path).tolist(), expected.tolist())

    def test_a_hub_data_file_name_is_passed_to_the_hub_literally(self):
        expected = self._stage("model.onnx", ["w 1.bin"])
        path = self.make_info().download_model()
        self.assertEqual(self._fetched(), ["model.onnx", "w 1.bin"])
        self.assertEqual(self._run(path).tolist(), expected.tolist())

    def test_the_file_onnxruntime_quantization_writes_is_fetched(self):
        import numpy as np
        import onnx
        from onnx import helper, numpy_helper, TensorProto

        build = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(build, ignore_errors=True))
        weight = np.random.default_rng(0).integers(-100, 100, (64, 64)).astype(np.int8)
        graph = helper.make_graph(
            [helper.make_node("Cast", ["W"], ["Wf"], to=TensorProto.FLOAT),
             helper.make_node("MatMul", ["X", "Wf"], ["Y"])], "g",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 64])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 64])],
            [numpy_helper.from_array(weight, name="W")])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        model.ir_version = 10
        # the layout quantize_dynamic(use_external_data_format=True) writes
        onnx.save_model(model, str(build / "model_int8.onnx"),
                        save_as_external_data=True, all_tensors_to_one_file=True,
                        location="model_int8.onnx.data", size_threshold=0)
        self.assertEqual(sorted(p.name for p in build.iterdir()),
                         ["model_int8.onnx", "model_int8.onnx.data"])
        for name in ("model_int8.onnx", "model_int8.onnx.data"):
            self.hub.stage(f"{HUB}/{name}", (build / name).read_bytes())

        path = self.make_info(model_url=f"{HUB}/model_int8.onnx").download_model()
        self.assertEqual(self._fetched(),
                         ["model_int8.onnx", "model_int8.onnx.data"])
        x = np.random.default_rng(1).standard_normal((1, 64)).astype(np.float32)
        expected = onnxruntime.InferenceSession(
            str(build / "model_int8.onnx"), providers=["CPUExecutionProvider"]).run(None, {"X": x})[0]
        session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        np.testing.assert_array_equal(session.run(None, {"X": x})[0], expected)
        np.testing.assert_allclose(expected, x @ weight.astype(np.float32), rtol=1e-4, atol=1e-3)

    def test_a_file_outside_the_folder_is_refused(self):
        for i, location in enumerate(("../weights.bin", "sub/../../weights.bin",
                                      "/etc/weights.bin", "..\\weights.bin",
                                      "C:/weights.bin")):
            with self.subTest(location=location):
                self.hub.downloads.clear()
                graph = f"model{i}.onnx"
                self.hub.stage(f"{HUB}/{graph}", _external_data_graph([location])[0])
                with self.assertRaisesRegex(ValueError, "outside its folder"):
                    self.make_info(model_url=f"{HUB}/{graph}").download_model()
                self.assertEqual(self._fetched(), [graph])

    def test_a_graph_without_external_data_fetches_nothing_else(self):
        expected = self._stage("model.onnx", [None, None])
        path = self.make_info().download_model()
        self.assertEqual(self._fetched(), ["model.onnx"])
        self.assertEqual(self._run(path).tolist(), expected.tolist())

    def test_the_graph_data_name_still_loads(self):
        expected = self._stage("model.onnx", ["model.onnx_data", "model.onnx_data"])
        path = self.make_info().download_model()
        self.assertEqual(self._fetched(), ["model.onnx", "model.onnx_data"])
        self.assertEqual(self._run(path).tolist(), expected.tolist())

    def test_a_named_file_comes_from_a_self_hosted_folder_too(self):
        graph, files, expected = _external_data_graph(["model.onnx.data"])
        url = "https://mirror.example.org/v/model.onnx?download=true"
        with self.stream({"model.onnx.data?download=true":
                              _mock_response(200, content=files["model.onnx.data"]),
                          "model.onnx?download=true": _mock_response(200, content=graph)}):
            path = self.make_info(model_url=url).download_model()
        self.assertEqual(self._run(path).tolist(), expected.tolist())


class TestLoad(HubTestCase):
    def test_load_gives_ttsvoice_the_graph_and_the_config_of_the_entry(self):
        self.hub.stage(f"{HUB}/model.onnx", b"onnxdata")
        self.hub.stage(f"{HUB}/config.json", {"audio": {"sample_rate": 22050}})
        self.hub.stage(f"{HUB}/tokens.txt", "a\nb\n")
        info = self.make_info(config_url=f"{HUB}/config.json",
                              tokens_url=f"{HUB}/tokens.txt")
        with patch("phoonnx.model_manager.TTSVoice") as voice_cls, \
                patch("phoonnx.model_manager.make_session") as make_session:
            info.load()
        kwargs = voice_cls.call_args.kwargs
        self.assertEqual(Path(kwargs["model_path"]).read_bytes(), b"onnxdata")
        self.assertIs(kwargs["session"], make_session.return_value)
        # a copy of the entry's config, with the entry's tokenizer
        self.assertIsNot(kwargs["config"], info.config)
        self.assertIs(kwargs["config"].tokenizer, info.config.tokenizer)
        self.assertEqual(kwargs["config"].sample_rate, 22050)

    def test_two_loads_of_one_entry_keep_their_own_settings(self):
        self.hub.stage(f"{HUB}/model.onnx", b"onnxdata")
        self.hub.stage(f"{HUB}/config.json", {"audio": {"sample_rate": 22050}})
        self.hub.stage(f"{HUB}/tokens.txt", "a\nb\n")
        info = self.make_info(config_url=f"{HUB}/config.json", tokens_url=f"{HUB}/tokens.txt")
        with patch("phoonnx.model_manager.TTSVoice") as voice_cls, \
                patch("phoonnx.model_manager.make_session"):
            info.load(threads=3)
            first = voice_cls.call_args.kwargs["config"]
            info.load()
            second = voice_cls.call_args.kwargs["config"]
        self.assertEqual(first.engine_params["threads"], 3)
        self.assertNotIn("threads", second.engine_params)
        self.assertNotIn("threads", info.config.engine_params)

    def test_a_streaming_config_splits_its_graph(self):
        self.hub.stage(f"{HUB}/model.onnx", b"onnxdata")
        self.hub.stage(f"{HUB}/config.json", {"audio": {"sample_rate": 22050}, "streaming": True})
        self.hub.stage(f"{HUB}/tokens.txt", "a\nb\n")
        info = self.make_info(config_url=f"{HUB}/config.json", tokens_url=f"{HUB}/tokens.txt")
        with patch("phoonnx.model_manager.TTSVoice") as voice_cls, \
                patch("phoonnx.model_manager.make_session") as make_session, \
                patch("phoonnx.engines.vits_split.ensure_split_vits",
                      return_value=("model.encoder.onnx", "model.decoder.onnx")) as split:
            info.load()
        self.assertTrue(str(split.call_args.args[0]).endswith("model.onnx"))
        self.assertEqual(make_session.call_args.args[0], "model.encoder.onnx")
        self.assertEqual(voice_cls.call_args.kwargs["model_path"], "model.encoder.onnx")
        self.assertEqual(voice_cls.call_args.kwargs["config"].engine_params["decoder_path"], "model.decoder.onnx")

    def test_a_split_voice_reads_its_encoder_through_the_streaming_adapter(self):
        from phoonnx.engines.vits import VitsAdapter
        from phoonnx.engines.vits_streaming import VitsStreamingAdapter
        for engine in (None, "vits", "piper"):
            with self.subTest(engine=engine):
                config = {"phoneme_type": "unicode", "alphabet": "unicode", "audio": {"sample_rate": 22050},
                          "phoneme_id_map": {"_": [0], "^": [1], "$": [2], "a": [3]}, "streaming": True}
                if engine:
                    config["engine"] = engine
                self.hub.stage(f"{HUB}/model.onnx", b"onnxdata")
                self.hub.stage(f"{HUB}/config.json", config)
                info = self.make_info(config_url=f"{HUB}/config.json", **({"engine": engine} if engine else {}))
                with patch("phoonnx.model_manager.make_session", return_value=MagicMock()), \
                        patch("phoonnx.engines.vits_streaming.VitsStreamingAdapter.configure_from_params"), \
                        patch("phoonnx.engines.vits_split.ensure_split_vits",
                              return_value=("model.encoder.onnx", "model.decoder.onnx")):
                    voice = info.load()
                self.assertIsInstance(voice.adapter, VitsStreamingAdapter)
                self.assertEqual(voice.model_path, "model.encoder.onnx")
        # a config that does not stream keeps the one-graph adapter
        self.hub.stage(f"{HUB}/config.json", {**config, "streaming": False})
        info = self.make_info(engine="vits", config_url=f"{HUB}/config.json")
        with patch("phoonnx.model_manager.make_session", return_value=MagicMock()):
            voice = info.load()
        self.assertIs(type(voice.adapter), VitsAdapter)

    def test_a_decoder_graph_is_found_beside_its_config(self):
        self.hub.stage(f"{HUB}/model.onnx", b"onnxdata")
        self.hub.stage(f"{HUB}/config.json", {"audio": {"sample_rate": 22050},
                                              "engine_params": {"decoder_path": "decoder.onnx"}})
        self.hub.stage(f"{HUB}/decoder.onnx", b"decoderdata")
        self.hub.stage(f"{HUB}/tokens.txt", "a\nb\n")
        info = self.make_info(config_url=f"{HUB}/config.json", tokens_url=f"{HUB}/tokens.txt")
        with patch("phoonnx.model_manager.TTSVoice") as voice_cls, \
                patch("phoonnx.model_manager.make_session"):
            info.load()
        decoder = voice_cls.call_args.kwargs["config"].engine_params["decoder_path"]
        self.assertEqual(Path(decoder), info.hub_path(info.config_url).parent / "decoder.onnx")

    def test_a_decoder_graph_the_config_names_is_downloaded_at_the_config_revision(self):
        rev = "0123456789abcdef0123456789abcdef01234567"
        pinned = f"https://huggingface.co/an-org/a-repo/resolve/{rev}"
        self.hub.stage(f"{pinned}/model.onnx", b"onnxdata")
        self.hub.stage(f"{pinned}/config.json", {"audio": {"sample_rate": 22050}, "phoneme_id_map": {"_": [0]},
                                                 "engine_params": {"decoder_path": "decoder.onnx"}})
        self.hub.stage(f"{pinned}/decoder.onnx", b"decoderdata")
        info = self.make_info(model_url=f"{pinned}/model.onnx", config_url=f"{pinned}/config.json")
        with patch("phoonnx.model_manager.TTSVoice") as voice_cls, \
                patch("phoonnx.model_manager.make_session"):
            info.load()
        self.assertIn(("an-org/a-repo", "decoder.onnx", rev), self.hub.downloads)
        decoder = Path(voice_cls.call_args.kwargs["config"].engine_params["decoder_path"])
        self.assertEqual(decoder, info.hub_path(info.config_url).parent / "decoder.onnx")
        self.assertEqual(decoder.read_bytes(), b"decoderdata")

    def test_an_entry_decoder_graph_wins_over_the_config_one(self):
        self.hub.stage(f"{HUB}/model.onnx", b"onnxdata")
        self.hub.stage(f"{HUB}/config.json", {"audio": {"sample_rate": 22050}, "phoneme_id_map": {"_": [0]},
                                              "engine_params": {"decoder_path": "decoder.onnx"}})
        self.hub.stage(f"{HUB}/entry_decoder.bin", b"entry")
        info = self.make_info(config_url=f"{HUB}/config.json",
                              aux_model_urls={"decoder_path": f"{HUB}/entry_decoder.bin"})
        with patch("phoonnx.model_manager.TTSVoice") as voice_cls, \
                patch("phoonnx.model_manager.make_session"):
            info.load()
        self.assertNotIn("decoder.onnx", [name for _, name, _ in self.hub.downloads])
        decoder = Path(voice_cls.call_args.kwargs["config"].engine_params["decoder_path"])
        self.assertEqual(decoder.read_bytes(), b"entry")

    def test_a_vocabulary_larger_than_the_embedding_is_refused(self):
        from phoonnx.errors import VoiceLoadError
        self.hub.stage(f"{HUB}/model.onnx", b"onnxdata")
        self.hub.stage(f"{HUB}/config.json", {
            "phoneme_type": "unicode", "alphabet": "unicode", "audio": {"sample_rate": 22050},
            "phoneme_id_map": {"_": [0], "^": [1], "$": [2], "a": [3], "b": [4]}, "num_symbols": 4})
        info = self.make_info(engine="piper", config_url=f"{HUB}/config.json")
        with patch("phoonnx.model_manager.make_session", return_value=MagicMock()), \
                self.assertRaises(VoiceLoadError):
            info.load()


    def test_a_chatterbox_voice_with_a_config_url_reads_its_tokenizer_and_lang_tokens(self):
        """A native chatterbox config holds no tokenizer; the entry's tokenizer.json and
        lang_tokens reach the voice as they do for an entry with no config."""
        bpe = Path(__file__).parent.parent / "fixtures" / "tokenizer_bpe_whitespace.json"
        self.hub.stage(f"{HUB}/model.onnx", b"onnxdata")
        self.hub.stage(f"{HUB}/phoonnx.json", {
            "phoonnx_version": "1.0.0", "engine": "chatterbox", "phoneme_type": "unicode",
            "alphabet": "unicode", "lang_code": "und", "audio": {"sample_rate": 24000},
            "num_symbols": 0, "phoneme_id_map": {}})
        self.hub.stage(f"{HUB}/tokenizer.json", json.loads(bpe.read_text()))
        info = self.make_info(engine="chatterbox", lang="ar-EG", phoneme_type="unicode",
                              alphabet="unicode", config_url=f"{HUB}/phoonnx.json",
                              tokenizer_config_url=f"{HUB}/tokenizer.json",
                              lang_tokens={"ar-EG": "eg"})
        with patch("phoonnx.model_manager.make_session"), \
                patch("phoonnx.engines.chatterbox.ChatterboxAdapter.configure"):
            voice = info.load()
        self.assertEqual(type(voice.adapter).__name__, "ChatterboxAdapter")
        self.assertEqual(voice.config.lang_tokens, {"ar-EG": "eg"})
        self.assertTrue(voice.config.add_diacritics)
        from phoonnx.tokenizer import load_chatterbox_tokenizer
        self.assertEqual(voice.config.tokenizer.tokenize("a b"),
                         load_chatterbox_tokenizer(str(bpe)).tokenize("a b"))


class TestEngineParams(HubTestCase):
    def test_empty_for_single_stage_engine(self):
        self.assertEqual(self.make_info().engine_params(), {})

    def test_vocoder_style_and_speaker_encoder_resolve(self):
        for name in ("vocoder.onnx", "style.bin", "speaker_encoder.onnx"):
            self.hub.stage(f"{HUB}/{name}", b"payload")
        self.hub.stage(f"{HUB}/vocoder.json", {"hop": 256})
        info = self.make_info(vocoder_url=f"{HUB}/vocoder.onnx",
                              vocoder_config_url=f"{HUB}/vocoder.json",
                              vocoder_type="hifigan",
                              style_url=f"{HUB}/style.bin",
                              speaker_encoder_url=f"{HUB}/speaker_encoder.onnx")
        params = info.engine_params()
        self.assertEqual(params["vocoder_type"], "hifigan")
        self.assertEqual(params["vocoder_config"], {"hop": 256})
        for key in ("vocoder_path", "style_path", "speaker_encoder_path"):
            self.assertTrue(str(params[key]).startswith(str(self.hub_root)))

    def test_a_parametric_vocoder_needs_no_model_file(self):
        self.hub.stage(f"{HUB}/vocoder.json", {"n_fft": 1024})
        info = self.make_info(vocoder_type="griffin_lim",
                              vocoder_config_url=f"{HUB}/vocoder.json")
        params = info.engine_params()
        self.assertEqual(params["vocoder_type"], "griffin_lim")
        self.assertEqual(params["vocoder_config"], {"n_fft": 1024})
        self.assertNotIn("vocoder_path", params)


class TestDownloadAll(HubTestCase):
    def test_every_artifact_a_voice_needs_is_fetched(self):
        self.hub.stage(f"{HUB}/model.onnx", b"onnxdata")
        self.hub.stage(f"{HUB}/config.json", {"sample_rate": 22050})
        self.hub.stage(f"{HUB}/vocab.json", {"a": 1})
        self.hub.stage(f"{HUB}/tokenizer_config.json", {"unk_token": "<unk>"})
        info = self.make_info(config_url=f"{HUB}/config.json",
                              vocab_url=f"{HUB}/vocab.json",
                              tokenizer_config_url=f"{HUB}/tokenizer_config.json")
        model_path = info.download_all()
        self.assertEqual(model_path.read_bytes(), b"onnxdata")
        pulled = {name for _, name, _ in self.hub.downloads}
        self.assertLessEqual({"model.onnx", "config.json", "vocab.json",
                              "tokenizer_config.json"}, pulled)


class TestVoskDictionary(HubTestCase):
    """The vosk pronunciation dictionary is an optional, large (tens of MB)
    artifact: a failed fetch must degrade to rule-based g2p, not fail voice
    construction."""

    CONFIG = {"engine": "vosk", "phoneme_id_map": {"_": [0], "a0": [1]}, "audio": {"sample_rate": 22050}}

    def test_dictionary_is_fetched_alongside_the_model(self):
        self.hub.stage(f"{HUB}/model.onnx", b"onnxdata")
        self.hub.stage(f"{HUB}/dictionary", b"word phonemes\n")
        info = self.make_info(dictionary_url=f"{HUB}/dictionary")
        info.download_all()
        pulled = {name for _, name, _ in self.hub.downloads}
        self.assertIn("dictionary", pulled)

    def test_dictionary_becomes_the_phonemizer_model(self):
        self.hub.stage(f"{HUB}/dictionary", b"word phonemes\n")
        self.hub.stage(f"{HUB}/config.json", self.CONFIG)
        info = self.make_info(dictionary_url=f"{HUB}/dictionary", config_url=f"{HUB}/config.json")
        self.assertTrue(info.config.phonemizer_model)
        self.assertTrue(os.path.exists(info.config.phonemizer_model))

    def test_a_failed_fetch_degrades_instead_of_raising(self):
        self.hub.errors["dictionary"] = ConnectionError("offline")
        self.hub.stage(f"{HUB}/config.json", self.CONFIG)
        info = self.make_info(dictionary_url=f"{HUB}/dictionary", config_url=f"{HUB}/config.json")
        with patch("phoonnx.model_manager.LOG") as mock_log:
            self.assertIsNone(info.download_dictionary())
            self.assertTrue(mock_log.warning.called)
        # the config still builds - no phonemizer_model, rule-based g2p only
        self.assertFalse(info.config.phonemizer_model)

    def test_download_all_does_not_raise_when_the_dictionary_is_unreachable(self):
        self.hub.stage(f"{HUB}/model.onnx", b"onnxdata")
        self.hub.errors["dictionary"] = ConnectionError("offline")
        info = self.make_info(dictionary_url=f"{HUB}/dictionary")
        model_path = info.download_all()
        self.assertEqual(model_path.read_bytes(), b"onnxdata")


class TestLoadProviders(HubTestCase):
    @patch("phoonnx.model_manager.VoiceConfig")
    @patch("phoonnx.model_manager.make_session")
    @patch("phoonnx.model_manager.resolve_providers")
    @patch("phoonnx.model_manager.TTSVoice")
    @patch("phoonnx.downloads.requests.get")
    def test_load_engine_without_config_url_uses_requested_providers(
            self, mock_get, mock_ttsvoice_cls, mock_resolve_providers,
            mock_make_session, mock_voiceconfig_cls):
        info = self.make_info(engine=Engine.SUPERTONIC,
                              model_url="https://example.com/model.onnx")

        def side_effect(url, timeout=None, stream=None):
            if stream:
                resp = _mock_response(200, content=b"data")
                cm = MagicMock()
                cm.__enter__.return_value = resp
                return cm
            return _mock_response(200, content=b'{"vocab": {}}')

        mock_get.side_effect = side_effect
        fake_config = MagicMock()
        fake_config.engine_params = {}
        mock_voiceconfig_cls.from_dict.return_value = fake_config
        first_requested = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        first_resolved = [
            ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}),
            "CPUExecutionProvider",
        ]
        second_requested = ["CPUExecutionProvider"]
        second_resolved = ["CPUExecutionProvider"]
        mock_resolve_providers.side_effect = [first_resolved, second_resolved]
        session = MagicMock()
        mock_make_session.return_value = session
        fake_voice = MagicMock()
        mock_ttsvoice_cls.return_value = fake_voice
        first_result = info.load(providers=first_requested)
        first_config = mock_ttsvoice_cls.call_args.kwargs["config"]
        self.assertEqual(first_config.engine_params["providers"], first_resolved)

        second_result = info.load(providers=second_requested)

        self.assertEqual(
            mock_resolve_providers.call_args_list,
            [unittest.mock.call(first_requested),
             unittest.mock.call(second_requested)],
        )
        self.assertEqual(
            mock_make_session.call_args_list,
            [
                unittest.mock.call(info.voice_path / "model.onnx",
                                   providers=first_resolved, threads=None),
                unittest.mock.call(info.voice_path / "model.onnx",
                                   providers=second_resolved, threads=None),
            ],
        )
        # each load gives its voice its own config
        self.assertEqual(mock_ttsvoice_cls.call_args.kwargs["config"].engine_params["providers"],
                         second_resolved)
        self.assertEqual(first_config.engine_params["providers"], first_resolved)
        self.assertEqual(first_result, fake_voice)
        self.assertEqual(second_result, fake_voice)

    @patch("phoonnx.model_manager.VoiceConfig")
    @patch("phoonnx.model_manager.make_session")
    @patch("phoonnx.model_manager.TTSVoice")
    @patch("phoonnx.downloads.requests.get")
    def test_load_engine_without_config_url_uses_requested_threads(
            self, mock_get, mock_ttsvoice_cls, mock_make_session, mock_voiceconfig_cls):
        info = self.make_info(engine=Engine.SUPERTONIC, model_url="https://example.com/model.onnx")

        def side_effect(url, timeout=None, stream=None):
            if stream:
                cm = MagicMock()
                cm.__enter__.return_value = _mock_response(200, content=b"data")
                return cm
            return _mock_response(200, content=b'{"vocab": {}}')

        mock_get.side_effect = side_effect
        fake_config = MagicMock()
        fake_config.engine_params = {}
        mock_voiceconfig_cls.from_dict.return_value = fake_config
        info.load(providers=["CPUExecutionProvider"], threads=2)
        self.assertEqual(mock_make_session.call_args.kwargs["threads"], 2)
        # the auxiliary graphs of the engine read the same count
        self.assertEqual(mock_ttsvoice_cls.call_args.kwargs["config"].engine_params["threads"], 2)


class TestTTSModelInfoStringEnumCoercion(HubTestCase):
    def test_string_engine_alphabet_phoneme_type_coerced(self):
        info = self.make_info(engine="piper", alphabet="ipa", phoneme_type="espeak")
        self.assertEqual(info.engine, Engine.PIPER)
        self.assertEqual(info.alphabet, Alphabet.IPA)
        self.assertEqual(info.phoneme_type, PhonemeType.ESPEAK)

    def test_invalid_enum_value_raises(self):
        with self.assertRaises(ValueError):
            self.make_info(engine="not-a-real-engine")

    def test_display_name_placeholder_resolution(self):
        info = self.make_info(engine="piper", phoneme_type="espeak", display_name="{engine}/{phoneme_type}")
        self.assertEqual(info.display_name, "piper/espeak")

    def test_requires_reference_defaults_false(self):
        info = self.make_info(engine="piper")
        self.assertFalse(info.requires_reference)

    def test_requires_reference_round_trips_through_to_dict(self):
        info = self.make_info(engine="chatterbox", requires_reference=True)
        self.assertTrue(info.requires_reference)
        d = info.to_dict()
        self.assertTrue(d["requires_reference"])
        restored = TTSModelInfo(**d)
        self.assertTrue(restored.requires_reference)


class TestChatterboxIndexRequiresReference(unittest.TestCase):
    """Chatterbox is a zero-shot cloning engine: every catalog entry needs a
    caller-supplied reference clip and can never succeed from a bare
    (text, lang) request. The index carries that as ``requires_reference``
    so a catalog sweep can skip these instead of rediscovering the same
    failure every run."""

    def test_every_chatterbox_entry_is_flagged(self):
        index_dir = Path(__file__).resolve().parents[2] / "phoonnx" / "voice_index"
        with open(index_dir / "chatterbox.json", "r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertGreater(len(data), 0)
        for voice_id, voice_dict in data.items():
            info = TTSModelInfo(**voice_dict)
            self.assertTrue(info.requires_reference, f"{voice_id} should require a reference clip")


class TestStyleTTS2IndexRequiresReference(unittest.TestCase):
    """bsc/es-styletts2 and bsc/ca-styletts2 are the zero-shot cloning variants
    of the BSC StyleTTS2 voices: their ONNX graph declares a ``style`` input
    but the index entry carries no ``style_url``, so synthesis needs a
    caller-supplied ``speaker_reference``. Their siblings (``bsc/es-cml*``,
    ``bsc/ca-bet`` etc.) share the same graph but add a fixed ``style_url``
    for one speaker, so they synthesize from a bare (text, lang) request and
    must NOT carry the flag."""

    def _load(self):
        index_dir = Path(__file__).resolve().parents[2] / "phoonnx" / "voice_index"
        with open(index_dir / "styletts2.json", "r", encoding="utf-8") as f:
            return json.load(f)

    def test_zero_shot_bsc_entries_are_flagged(self):
        data = self._load()
        for voice_id in ("bsc/es-styletts2", "bsc/ca-styletts2"):
            info = TTSModelInfo(**data[voice_id])
            self.assertTrue(info.requires_reference, f"{voice_id} should require a reference clip")

    def test_fixed_style_siblings_are_not_flagged(self):
        data = self._load()
        siblings = [vid for vid in data if vid.startswith("bsc/es-cml") or (
            vid.startswith("bsc/ca-") and vid != "bsc/ca-styletts2")]
        self.assertGreater(len(siblings), 0)
        for voice_id in siblings:
            info = TTSModelInfo(**data[voice_id])
            self.assertFalse(info.requires_reference, f"{voice_id} carries a style_url and should not require a reference clip")


class TestPhonemizerLangOverride(HubTestCase):
    """piper_community/raphaelmerx/tdt-TL_joao is a healthy voice trained with
    Portuguese espeak (its own config.json says espeak voice "pt"), but the
    catalogue lang "tdt-TL" is display/discovery metadata only -- no
    phonemizer serves Tetun. ``phonemizer_lang`` lets the index say which
    language the voice actually phonemizes as, without disturbing ``lang``
    (which stays catalogue-facing, e.g. for get_lang_voices).
    """

    def test_field_round_trips_through_to_dict_and_kwargs(self):
        info = self.make_info(lang="tdt-TL", phonemizer_lang="pt")
        d = info.to_dict()
        self.assertEqual(d["phonemizer_lang"], "pt")
        rehydrated = TTSModelInfo(**d)
        self.assertEqual(rehydrated.phonemizer_lang, "pt")
        self.assertEqual(rehydrated.lang, "tdt-TL")

    def test_default_is_none_and_survives_round_trip(self):
        info = self.make_info(lang="en-US")
        self.assertIsNone(info.phonemizer_lang)
        d = info.to_dict()
        self.assertIsNone(d["phonemizer_lang"])
        self.assertIsNone(TTSModelInfo(**d).phonemizer_lang)

    def test_phonemizer_lang_sets_the_phonemizer_and_lang_the_text(self):
        # No config_url: config resolution starts from the graphemes/unicode
        # default dict, isolating what the index passes to VoiceConfig.from_dict.
        info = self.make_info(lang="tdt-TL", phonemizer_lang="pt",
                              phoneme_type="espeak", alphabet="ipa",
                              engine="libratts")
        self.assertEqual((info.config.lang_code, info.config.phonemizer_lang), ("tdt-TL", "pt"))
        self.assertEqual(info.lang, "tdt-TL")

    def test_an_es_co_entry_normalises_as_es_co_and_phonemizes_as_es_419(self):
        info = self.make_info(lang="es-CO", phonemizer_lang="es-419",
                              phoneme_type="espeak", alphabet="ipa", engine="libratts")
        from phoonnx.voice import TTSVoice
        frontend = TTSVoice(session=None, config=info.config).frontend
        self.assertEqual((frontend.config.lang, frontend.config.phonemizer_lang), ("es-CO", "es-419"))

    def test_without_phonemizer_lang_index_lang_still_wins(self):
        # Regression guard for the kakao-enterprise/vits-ljs shape: an entry
        # with lang="en-US" and no phonemizer_lang must still resolve to the
        # index lang, exactly as before this field existed.
        info = self.make_info(lang="en-US", phoneme_type="espeak",
                              alphabet="ipa", engine="libratts")
        self.assertEqual(info.config.lang_code, "en-US")

    def test_bare_en_espeak_voice_keeps_the_espeak_en_voice(self):
        # The index names this voice "en", and its phonemizer gets "en", which
        # espeak reads with its en-gb voice. The default region (en-GB) is for
        # lookup only: espeak reads en-GB with en-gb-x-rp, another voice.
        from importlib import resources
        from scriptconv_copyleft.phonemizers.mul import EspeakPhonemizer
        with resources.files("phoonnx.voice_index").joinpath(
                "piper_community.json").open("r", encoding="utf-8") as f:
            entry = json.load(f)["piper_community/agentvibe/en_16Speakers"]
        info = self.make_info(lang=entry["lang"], phoneme_type=entry["phoneme_type"],
                              alphabet=entry["alphabet"], engine="libratts")
        self.assertEqual(info.config.lang_code, "en")
        self.assertEqual(EspeakPhonemizer.get_lang(info.config.lang_code), "en-gb")

    def test_real_tdt_tl_joao_entry_carries_phonemizer_lang(self):
        import json as _json
        from importlib import resources
        with resources.files("phoonnx.voice_index").joinpath(
                "piper_community.json").open("r", encoding="utf-8") as f:
            index = _json.load(f)
        entry = index["piper_community/raphaelmerx/tdt-TL_joao"]
        self.assertEqual(entry["phonemizer_lang"], "pt")
        self.assertEqual(entry["lang"], "tdt-TL")


class TestIndexPunctuation(HubTestCase):
    """The Kokoro configs do not say that the model learned punctuation, so a question reached
    the voice as a statement and a comma as nothing. The index entry says it."""

    CONFIG = {"phoonnx_version": "1", "engine": "styletts2", "phoneme_type": "espeak", "alphabet": "ipa",
              "lang_code": "fr", "num_symbols": 4, "audio": {"sample_rate": 24000},
              "phoneme_id_map": {"$": 0, ";": 1, "?": 2, "a": 3}}

    def keeps(self, stated=None, **index):
        config = dict(self.CONFIG, **({} if stated is None else {"keep_punctuation": stated}))
        info = self.make_info(lang="fr", engine="styletts2", phoneme_type="espeak", alphabet="ipa",
                              config_url="https://example.com/config.json", **index)
        with patch.object(TTSModelInfo, "download_config", return_value=config):
            return info.config.keep_punctuation

    def test_the_index_fills_a_config_that_does_not_say(self):
        self.assertFalse(self.keeps())
        self.assertTrue(self.keeps(keep_punctuation=True))

    def test_a_config_that_says_wins(self):
        self.assertFalse(self.keeps(stated=False, keep_punctuation=True))
        self.assertTrue(self.keeps(stated=True, keep_punctuation=False))

    # The voices whose model learned the marks, by index file. A new mark needs the same proof:
    # the text step of the training keeps ", . ? ! : ;" as they are.
    MARKED = {
        "ghananlp.json": {"ghananlpcommunity/poto-tts-kokoro-gh"},
        "optispeech.json": {f"hf_community/mush42/optispeech-{name}" for name in (
            "lightspeech-en-us-emily", "lightspeech-en-us-mike", "convnext-en-us-emily")},
        "styletts2.json": {
            "ddatt/en-styletts2", "kokoro/af", "kokoro/ff_siwis",
            *(f"kokoro/af_{name}" for name in (
                "alloy", "aoede", "bella", "heart", "jessica", "kore", "nicole", "nova", "river", "sarah", "sky")),
            *(f"kokoro/am_{name}" for name in (
                "adam", "echo", "eric", "fenrir", "liam", "michael", "onyx", "puck", "santa")),
            *(f"kokoro/bf_{name}" for name in ("alice", "emma", "isabella", "lily")),
            *(f"kokoro/bm_{name}" for name in ("daniel", "fable", "george", "lewis")),
            *(f"kokoro-v11/{name}" for name in ("af_maple", "af_sol", "bf_vale")),
            *(f"kokoro-v019/{name}" for name in (
                "af", "af_bella", "af_nicole", "af_sarah", "af_sky", "am_adam", "am_michael",
                "bf_emma", "bf_isabella", "bm_george", "bm_lewis")),
            *(f"kittentts/{model}-expr-voice-{number}-{sex}" for model in ("nano-0.1", "nano-0.2", "mini-0.1")
              for number in (2, 3, 4, 5) for sex in "mf")},
        "transformers_community.json": {"hf_community/kakao-enterprise/vits-ljs-eng"},
    }

    def test_the_index_marks_these_voices_and_no_other(self):
        """The Coqui voices have no mark: their text cleaner writes ":" and ";" as ",", so the
        models did not learn these two ids."""
        index_dir = Path(__file__).resolve().parents[2] / "phoonnx" / "voice_index"
        marked = {}
        for path in index_dir.glob("*.json"):
            entries = json.loads(path.read_text(encoding="utf-8"))
            voices = {name for name, entry in entries.items() if entry.get("keep_punctuation") is not None}
            if voices:
                marked[path.name] = voices
                self.assertEqual({entries[name]["keep_punctuation"] for name in voices}, {True})
        self.assertEqual(marked, self.MARKED)
        self.assertEqual(sum(map(len, marked.values())), 74)


class ManagerTestCase(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        self.cache_path = os.path.join(self._tmpdir.name, "cache.json")
        expand_patcher = patch("phoonnx.model_manager.os.path.expanduser", return_value=self._tmpdir.name)
        self.addCleanup(expand_patcher.stop)
        expand_patcher.start()


class TestManagerLoadMalformed(ManagerTestCase):
    def test_load_skips_malformed_entries(self):
        manager = TTSModelManager(cache_path=self.cache_path)
        manager.cache["good/voice"] = {
            "voice_id": "good/voice",
            "lang": "en-US",
            "model_url": "https://example.com/model.onnx",
        }
        manager.cache["missing_required_field"] = {"voice_id": "bad/voice"}
        manager.cache["bad_engine_value"] = {
            "voice_id": "bad2/voice",
            "lang": "en-US",
            "model_url": "https://example.com/model.onnx",
            "engine": "not-a-real-engine",
        }
        manager.cache.store()
        manager.load()
        self.assertIn("good/voice", manager.voices)
        self.assertNotIn("missing_required_field", manager.voices)
        self.assertNotIn("bad_engine_value", manager.voices)

    def test_merge_default_voices_skips_bad_entries_and_stores(self):
        manager = TTSModelManager(cache_path=self.cache_path)
        manager.cache["user/voice"] = {"voice_id": "user/voice", "lang": "en-US",
                                       "model_url": "https://example.com/u.onnx"}
        manager.cache["user/bad"] = {"voice_id": "user/bad"}
        manager.merge_default_voices(store=True)
        bundled = {}
        for index_file in manager.voice_index_files():
            bundled.update(JsonStorage(str(index_file)))
        stored = list(JsonStorage(self.cache_path))
        self.assertEqual(stored, [*bundled, "user/voice", "user/bad"])
        self.assertIn("user/voice", manager.voices)
        self.assertNotIn("user/bad", manager.voices)


class TestManagerRegistry(ManagerTestCase):
    def test_all_voices_and_supported_langs(self):
        manager = TTSModelManager(cache_path=self.cache_path)
        v1 = TTSModelInfo(voice_id="a/1", lang="en-US", model_url="https://example.com/a.onnx")
        v2 = TTSModelInfo(voice_id="a/2", lang="pt-PT", model_url="https://example.com/b.onnx")
        manager.voices = {"a/1": v1, "a/2": v2}
        self.assertEqual(sorted(manager.all_voices, key=lambda v: v.voice_id), [v1, v2])
        self.assertEqual(manager.supported_langs, ["en-US", "pt-PT"])

    def test_clear_resets_voices_and_cache(self):
        manager = TTSModelManager(cache_path=self.cache_path)
        manager.voices = {"x": MagicMock()}
        manager.cache["x"] = {"voice_id": "x"}
        manager.clear()
        self.assertEqual(manager.voices, {})
        self.assertEqual(len(manager.cache), 0)

    def test_add_voice_persists_to_cache(self):
        manager = TTSModelManager(cache_path=self.cache_path)
        voice = TTSModelInfo(voice_id="a/1", lang="en-US", model_url="https://example.com/a.onnx")
        manager.add_voice(voice)
        self.assertIn("a/1", manager.voices)
        self.assertEqual(manager.cache["a/1"]["voice_id"], "a/1")

    def test_save_persists_all_voices(self):
        manager = TTSModelManager(cache_path=self.cache_path)
        voice = TTSModelInfo(voice_id="a/1", lang="en-US", model_url="https://example.com/a.onnx")
        manager.voices = {"a/1": voice}
        manager.save()
        manager.cache.reload()
        self.assertIn("a/1", manager.cache)
        self.assertEqual(manager.cache["a/1"]["model_url"], "https://example.com/a.onnx")

    def test_get_lang_voices_filters_by_match(self):
        manager = TTSModelManager(cache_path=self.cache_path)
        v_en = TTSModelInfo(voice_id="a/1", lang="en-US", model_url="https://example.com/a.onnx")
        v_pt = TTSModelInfo(voice_id="a/2", lang="pt-PT", model_url="https://example.com/b.onnx")
        manager.voices = {"a/1": v_en, "a/2": v_pt}
        result = manager.get_lang_voices("en-US")
        self.assertEqual(result, [v_en])

    def test_get_lang_voices_unknown_lang_returns_empty(self):
        manager = TTSModelManager(cache_path=self.cache_path)
        v_en = TTSModelInfo(voice_id="a/1", lang="en-US", model_url="https://example.com/a.onnx")
        manager.voices = {"a/1": v_en}
        result = manager.get_lang_voices("zz-ZZ")
        self.assertEqual(result, [])


def _scan(voices, lang):
    """The lookup with nothing kept: every voice's distance, every time."""
    from phoonnx.model_manager import _voice_distance
    ranked = sorted(((v, _voice_distance(v, lang)) for v in voices.values()),
                    key=lambda k: k[1])
    return [v.voice_id for v, distance in ranked if distance[0] <= 10]


class TestLangVoicesAreKeptPerLanguage(ManagerTestCase):
    """Kept answers must equal a full scan, per language."""

    def _manager(self, *langs):
        manager = TTSModelManager(cache_path=self.cache_path)
        manager.voices = {f"v/{lang}": TTSModelInfo(voice_id=f"v/{lang}", lang=lang,
                                                    model_url=f"https://example.com/{lang}.onnx")
                          for lang in langs}
        return manager

    def _counting(self):
        from phoonnx.util import match_lang
        return patch("phoonnx.util.match_lang", side_effect=match_lang)

    def test_the_bundled_index_gives_the_answers_of_a_full_scan(self):
        manager = TTSModelManager(cache_path=self.cache_path)
        manager.merge_default_voices()
        langs = ["en", "en-US", "en-GB", "pt", "pt-BR", "gl", "apc-LB", "ar-EG", "ar", "zz-ZZ"]
        expected = {lang: _scan(manager.voices, lang) for lang in langs}
        self.assertTrue(expected["pt-BR"])
        self.assertEqual(expected["zz-ZZ"], [], "an unknown language has no voice")
        # Asked in another order first, so each answer is read back from what
        # the other languages left behind.
        for lang in reversed(langs):
            manager.get_lang_voices(lang)
        for lang in langs:
            with self.subTest(lang=lang):
                self.assertEqual([v.voice_id for v in manager.get_lang_voices(lang)],
                                 expected[lang])

    def test_the_distances_are_measured_once_per_language(self):
        manager = self._manager("en-US", "en-GB", "pt-PT")
        with self._counting() as distance:
            for _ in range(5):
                manager.get_lang_voices("en-US")
                manager.get_lang_voices("pt-PT")
        self.assertEqual(distance.call_count, 2 * 3,
                         "one scan of the three voices per language, not per sentence")

    def test_a_new_voice_is_seen(self):
        manager = self._manager("en-US")
        self.assertEqual(manager.get_lang_voices("pt-PT"), [])
        manager.add_voice(TTSModelInfo(voice_id="v/pt-PT", lang="pt-PT",
                                       model_url="https://example.com/pt.onnx"))
        with self._counting() as distance:
            for _ in range(3):
                self.assertEqual([v.voice_id for v in manager.get_lang_voices("pt-PT")],
                                 ["v/pt-PT"])
        self.assertEqual(distance.call_count, 2, "one new scan of the two voices")

    def test_a_new_registry_is_seen(self):
        manager = self._manager("en-US")
        self.assertEqual(manager.get_lang_voices("pt-PT"), [])
        manager.voices = self._manager("pt-PT").voices
        with self._counting() as distance:
            for _ in range(3):
                self.assertEqual([v.voice_id for v in manager.get_lang_voices("pt-PT")],
                                 ["v/pt-PT"])
        self.assertEqual(distance.call_count, 1, "one new scan of the one voice")

    def test_a_voice_without_a_language_is_never_kept_out(self):
        # A voice takes its language when its config loads. Until then it is
        # out of every answer, and an answer kept from then would leave it out.
        manager = self._manager("en-GB")
        bare = TTSModelInfo(voice_id="v/bare", lang="", model_url="https://example.com/bare.onnx")
        manager.add_voice(bare)
        self.assertEqual([v.voice_id for v in manager.get_lang_voices("en-US")], ["v/en-GB"])
        bare.lang = "en-US"
        self.assertEqual([v.voice_id for v in manager.get_lang_voices("en-US")],
                         ["v/bare", "v/en-GB"])

    def test_a_voice_that_gets_its_language_during_a_scan_is_not_left_out(self):
        bare = TTSModelInfo(voice_id="v/bare", lang="", model_url="https://example.com/bare.onnx")
        manager = self._manager("en-GB")
        manager.voices = {"v/bare": bare, **manager.voices}
        # The scan has passed the bare voice when its config load fills its lang.
        release, worker, racing = self._paused_scan(manager, "en-US", at="en-GB")
        bare.lang = "en-US"
        release.set()
        worker.join(10)
        self.assertFalse(worker.is_alive())

        self.assertEqual(racing, [["v/en-GB"]])
        self.assertEqual([v.voice_id for v in manager.get_lang_voices("en-US")],
                         ["v/bare", "v/en-GB"])

    def test_add_voice_replaces_the_registry(self):
        manager = self._manager("en-US")
        before = manager.voices
        manager.add_voice(TTSModelInfo(voice_id="v/pt-PT", lang="pt-PT",
                                       model_url="https://example.com/pt.onnx"))
        self.assertIsNot(manager.voices, before)
        self.assertEqual(list(before), ["v/en-US"])
        self.assertEqual(list(manager.voices), ["v/en-US", "v/pt-PT"])

    def test_a_caller_cannot_change_the_answer_of_the_next(self):
        manager = self._manager("en-US")
        manager.get_lang_voices("en-US").clear()
        self.assertEqual([v.voice_id for v in manager.get_lang_voices("en-US")], ["v/en-US"])

    def _paused_scan(self, manager, lang, at=None):
        """Start a lookup of ``lang`` in a thread, paused inside its scan
        (at the voice whose lang is ``at``, else at the first voice)."""
        from phoonnx.util import match_lang
        inside, release, answer = threading.Event(), threading.Event(), []

        def distance(voice_lang, target):
            if (target == lang and threading.current_thread() is worker
                    and at in (None, voice_lang)):
                inside.set()
                self.assertTrue(release.wait(10), "the paused scan was never released")
            return match_lang(voice_lang, target)

        worker = threading.Thread(
            target=lambda: answer.append([v.voice_id for v in manager.get_lang_voices(lang)]))
        distance_patch = patch("phoonnx.util.match_lang", side_effect=distance)
        distance_patch.start()
        self.addCleanup(distance_patch.stop)
        worker.start()
        self.assertTrue(inside.wait(10), "the lookup never reached its scan")
        return release, worker, answer

    def test_two_languages_at_once_keep_their_own_answers(self):
        manager = self._manager("en-US", "en-GB", "pt-PT", "pt-BR")
        expected = {lang: _scan(manager.voices, lang) for lang in ("en-US", "pt-PT")}
        self.assertNotEqual(expected["en-US"], expected["pt-PT"])

        # The English lookup stops inside its scan; the Portuguese one runs
        # from start to end meanwhile, over the same registry.
        release, worker, english = self._paused_scan(manager, "en-US")
        portuguese = [v.voice_id for v in manager.get_lang_voices("pt-PT")]
        release.set()
        worker.join(10)
        self.assertFalse(worker.is_alive())

        self.assertEqual(english, [expected["en-US"]])
        self.assertEqual(portuguese, expected["pt-PT"])
        with self._counting() as distance:
            for lang in ("en-US", "pt-PT"):
                self.assertEqual([v.voice_id for v in manager.get_lang_voices(lang)],
                                 expected[lang])
        self.assertEqual(distance.call_count, 0, "both answers were kept")

    def test_a_scan_of_a_replaced_registry_is_not_kept(self):
        manager = self._manager("en-US")
        release, worker, old_answer = self._paused_scan(manager, "en-US")
        # The registry is rebuilt while the scan of the old one is paused.
        manager.voices = self._manager("en-GB").voices
        release.set()
        worker.join(10)
        self.assertFalse(worker.is_alive())

        self.assertEqual(old_answer, [["v/en-US"]])
        self.assertEqual([v.voice_id for v in manager.get_lang_voices("en-US")], ["v/en-GB"])


class TestGetAvailableVoiceIdsBySource(ManagerTestCase):
    def test_groups_by_source(self):
        manager = TTSModelManager(cache_path=self.cache_path)
        result = manager.get_available_voice_ids_by_source()
        self.assertIn("piper", result)
        self.assertIsInstance(result["piper"], list)
        self.assertEqual(result["piper"], sorted(result["piper"]))


class TestDownloadVoiceById(ManagerTestCase):
    def test_voice_found_in_registry(self):
        manager = TTSModelManager(cache_path=self.cache_path)
        voice = MagicMock()
        manager.voices = {"registry/voice": voice}
        result = manager.download_voice_by_id("registry/voice")
        self.assertTrue(result)
        voice.download_all.assert_called_once()

    def test_voice_found_only_in_on_disk_index(self):
        manager = TTSModelManager(cache_path=self.cache_path)
        manager.voices = {}
        with patch.object(TTSModelInfo, "download_all") as mock_download:
            result = manager.download_voice_by_id("piper/ar_JO-kareem-low")
        self.assertTrue(result)
        mock_download.assert_called_once()

    def test_voice_not_found_anywhere_returns_false(self):
        manager = TTSModelManager(cache_path=self.cache_path)
        manager.voices = {}
        result = manager.download_voice_by_id("totally/unknown-voice-id-xyz")
        self.assertFalse(result)


class TestFullSerializationRoundTrip(ManagerTestCase):
    """Adversarial: every optional TTSModelInfo field must survive save/reload
    and add_voice/reload, including enums, nested dicts, and the aux-graph
    URLs used by StyleTTS2/Kokoro, YourTTS, F5-TTS and Chatterbox."""

    def _fully_populated_info(self):
        return TTSModelInfo(
            voice_id="full/voice",
            lang="en-US",
            model_url="https://example.com/model.onnx",
            config_url="https://example.com/config.json",
            vocab_url="https://example.com/vocab.json",
            tokenizer_config_url="https://example.com/tokenizer_config.json",
            tokens_url="https://example.com/tokens.txt",
            phoneme_map_url="https://example.com/phoneme_map.json",
            phoneme_type="espeak",
            phonemizer_model="modern",
            alphabet="ipa",
            engine="piper",
            vocab_override={"a": 0, "b": 1},
            vocoder_url="https://example.com/vocoder.onnx",
            vocoder_config_url="https://example.com/vocoder.json",
            vocoder_type="hifigan",
            style_url="https://example.com/style.bin",
            speaker_encoder_url="https://example.com/enc.onnx",
            speaker_encoder_type="dvector",
            aux_model_urls={"preprocess_path": "https://example.com/pre.onnx",
                             "decode_path": "https://example.com/dec.onnx"},
            speech_encoder_url="https://example.com/speech_encoder.onnx",
            embed_tokens_url="https://example.com/embed_tokens.onnx",
            conditional_decoder_url="https://example.com/conditional_decoder.onnx",
            lang_tokens={"en-US": "en", "en-GB": "eg"},
            display_name="full voice",
        )

    def _assert_full_equality(self, original, reloaded):
        for f in original.__dataclass_fields__:
            self.assertEqual(getattr(original, f), getattr(reloaded, f), msg=f"field {f} mismatch")

    def test_save_round_trip_preserves_every_field(self):
        manager = TTSModelManager(cache_path=self.cache_path)
        voice = self._fully_populated_info()
        manager.voices = {voice.voice_id: voice}
        manager.save()

        reloaded_manager = TTSModelManager(cache_path=self.cache_path)
        reloaded_manager.load()
        reloaded = reloaded_manager.voices["full/voice"]
        self._assert_full_equality(voice, reloaded)

    def test_add_voice_round_trip_preserves_every_field(self):
        manager = TTSModelManager(cache_path=self.cache_path)
        voice = self._fully_populated_info()
        manager.add_voice(voice)
        manager.cache.store()

        reloaded_manager = TTSModelManager(cache_path=self.cache_path)
        reloaded_manager.load()
        reloaded = reloaded_manager.voices["full/voice"]
        self._assert_full_equality(voice, reloaded)

    def test_bundled_index_style_dict_still_deserializes(self):
        # Matches the plain-dict-with-None-values format used by voice_index/*.json
        bundled_dict = {
            "voice_id": "chatterbox/base/en",
            "model_url": "https://example.com/language_model.onnx",
            "speech_encoder_url": "https://example.com/speech_encoder.onnx",
            "embed_tokens_url": "https://example.com/embed_tokens.onnx",
            "conditional_decoder_url": "https://example.com/conditional_decoder.onnx",
            "tokenizer_config_url": "https://example.com/tokenizer.json",
            "config_url": None,
            "vocab_url": None,
            "tokens_url": None,
            "phoneme_map_url": None,
            "phoneme_type": "unicode",
            "alphabet": "unicode",
            "engine": "chatterbox",
            "lang": "en-US",
        }
        info = TTSModelInfo(**bundled_dict)
        self.assertEqual(info.speech_encoder_url, bundled_dict["speech_encoder_url"])
        self.assertEqual(info.embed_tokens_url, bundled_dict["embed_tokens_url"])
        self.assertEqual(info.conditional_decoder_url, bundled_dict["conditional_decoder_url"])
        self.assertEqual(info.engine, Engine.CHATTERBOX)
        self.assertEqual(info.phoneme_type, PhonemeType.UNICODE)

    def test_to_dict_enum_fields_are_plain_strings(self):
        voice = self._fully_populated_info()
        d = voice.to_dict()
        self.assertEqual(d["engine"], "piper")
        self.assertEqual(d["alphabet"], "ipa")
        self.assertEqual(d["phoneme_type"], "espeak")
        # must be JSON serializable without a custom encoder
        json.dumps(d)


class TestLanglessVoiceRoundTrip(ManagerTestCase):
    """A voice added with no ``lang`` takes it from its config. The catalogue
    lang gets the default region, but the phonemizer must keep the config
    language after a save and a reload, or espeak reads ``en-GB`` with its
    en-gb-x-rp voice instead of en-gb."""

    def test_reloaded_voice_keeps_its_phonemizer_language(self):
        from linguatag import standardize_lang, with_default_region
        from scriptconv_copyleft.phonemizers.mul import EspeakPhonemizer
        for voice in ("en", "pt", "es"):
            with self.subTest(espeak_voice=voice):
                config = {"phoneme_type": "espeak", "espeak": {"voice": voice},
                          "phoneme_id_map": {"_": [0], "a": [1]}, "audio": {"sample_rate": 22050}}
                voice_id = f"user/{voice}"
                with patch.object(TTSModelInfo, "download_config",
                                  lambda self, c=config: json.loads(json.dumps(c))):
                    manager = TTSModelManager(cache_path=self.cache_path)
                    info = TTSModelInfo(voice_id=voice_id, lang="",
                                        model_url=f"{HUB}/model.onnx",
                                        config_url=f"{HUB}/config.json")
                    first = info.config.phonemizer_lang or info.config.lang_code
                    manager.add_voice(info)
                    manager.save()

                    reloaded_manager = TTSModelManager(cache_path=self.cache_path)
                    reloaded_manager.load()
                    reloaded = reloaded_manager.voices[voice_id]
                    second = reloaded.config.phonemizer_lang or reloaded.config.lang_code

                self.assertEqual(first, standardize_lang(voice))
                self.assertEqual(second, standardize_lang(voice))
                self.assertEqual(EspeakPhonemizer.get_lang(second),
                                 EspeakPhonemizer.get_lang(voice))
                self.assertEqual(reloaded.lang, with_default_region(voice))


class TestVoiceIndexSources(unittest.TestCase):
    def test_every_bundled_index_is_listed(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        manager = TTSModelManager(cache_path=os.path.join(tmp.name, "cache.json"))
        base_path = TTSModelManager.voice_index_path()
        on_disk = {p.stem.lower() for p in base_path.glob("*.json")}
        listed = set(manager.get_available_voice_ids_by_source().keys())
        self.assertEqual(on_disk, listed)

    def test_index_files_cover_the_whole_directory(self):
        base_path = TTSModelManager.voice_index_path()
        self.assertEqual(set(TTSModelManager.voice_index_files()),
                         set(base_path.glob("*.json")))


if __name__ == "__main__":
    unittest.main()


class TestCatalogDoesNotTouchDisk(unittest.TestCase):
    """A voice's directory should exist because something was written into it,
    not because its catalog entry was constructed — building the catalog used to
    create one directory per voice (thousands) on every start."""

    def test_building_the_catalog_creates_no_directories(self):
        with tempfile.TemporaryDirectory() as home:
            with patch.dict(os.environ, {"HOME": home}):
                mm = TTSModelManager()
                mm.merge_default_voices()
                self.assertTrue(mm.voices, "expected a populated catalog")
                created = [p for p in Path(home).rglob("*") if p.is_dir()]
                self.assertEqual(created, [], f"catalog created {len(created)} dirs")


# ---------------------------------------------------------------------------
# The shared HuggingFace cache
# ---------------------------------------------------------------------------

HUB = "https://huggingface.co/an-org/a-repo/resolve/main"


def _hub_500():
    """The hub client wraps a server error, keeping the response on it."""
    return HfHubHTTPError("500 Server Error", response=MagicMock(status_code=500))


class TestHfUrlParsing(unittest.TestCase):
    def test_non_hub_urls_are_declined(self):
        for url in ["https://example.com/model.onnx",
                    "https://huggingface.co/an-org/a-repo",
                    "https://not-huggingface.co/a/b/resolve/main/f.onnx"]:
            self.assertIsNone(_hf_fetch(url), url)

    def test_query_strings_are_ignored(self):
        with patch("phoonnx.downloads.hf_hub_download",
                   return_value="/cache/f.onnx") as dl:
            _hf_fetch(f"{HUB}/model.onnx?download=true")
        dl.assert_called_once()
        self.assertEqual(dl.call_args.kwargs["filename"], "model.onnx")

    def test_nested_paths_survive(self):
        with patch("phoonnx.downloads.hf_hub_download",
                   return_value="/cache/f.onnx") as dl:
            _hf_fetch(f"{HUB}/onnx/sub/model.onnx")
        self.assertEqual(dl.call_args.kwargs["filename"], "onnx/sub/model.onnx")


class TestHubImportedEagerly(unittest.TestCase):
    def test_the_hub_client_is_imported_at_module_scope(self):
        """Importing it inside the download call meant the first voice download
        decided where the hub cache and token live. Anything that had redirected
        ``expanduser`` by then — a test, a sandbox — got baked in for the life of
        the process."""
        self.assertTrue(callable(downloads.hf_hub_download))
        from huggingface_hub import constants
        self.assertTrue(Path(constants.HF_TOKEN_PATH).parent.name,
                        "the token path must be resolved, not empty")


class TestUnwritableCachePath(unittest.TestCase):
    def test_unwritable_cache_dir_raises_clear_error(self):
        tmpdir = tempfile.mkdtemp()
        self.addCleanup(lambda: (os.chmod(tmpdir, 0o700), __import__("shutil").rmtree(tmpdir)))
        os.chmod(tmpdir, 0o500)
        bad_path = os.path.join(tmpdir, "sub", "cache.json")
        with self.assertRaises(PermissionError):
            TTSModelManager(cache_path=bad_path)


class TestDiskSize(unittest.TestCase):
    """Measuring a voice, against a real hub cache layout on disk.

    The byte budget is only as good as this measurement: a ``disk_size`` that
    silently returns 0 does not fail loudly, it disables the budget and lets
    memory run unbounded. So these tests build the cache the hub actually
    writes — blobs, refs, and a snapshot of symlinks into the blobs — and read
    it back through the real ``huggingface_hub`` resolver rather than a stub.
    """

    REPO = "an-org/a-repo"
    URL = "https://huggingface.co/an-org/a-repo/resolve/main/"

    def setUp(self):
        from huggingface_hub import constants
        self._cache = tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR"))
        self.addCleanup(self._cache.cleanup)
        self.cache = Path(self._cache.name)
        patcher = patch.object(constants, "HF_HUB_CACHE", str(self.cache))
        self.addCleanup(patcher.stop)
        patcher.start()
        # a direct (non-hub) download must not touch the developer's cache
        dpatch = patch("phoonnx.downloads.HF_HUB_CACHE", str(self.cache))
        self.addCleanup(dpatch.stop)
        dpatch.start()

        self.root = self.cache / "models--an-org--a-repo"
        (self.root / "blobs").mkdir(parents=True)
        (self.root / "refs").mkdir()
        (self.root / "refs" / "main").write_text("cafebabe")
        self.snapshot = self.root / "snapshots" / "cafebabe"
        self.snapshot.mkdir(parents=True)

    def add(self, name, size):
        """Write ``name`` into the cache exactly as the hub would: a blob,
        with the snapshot entry a symlink pointing at it."""
        blob = self.root / "blobs" / f"{name}-sha"
        blob.write_bytes(b"x" * size)
        link = self.snapshot / name
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(blob)
        return blob

    def test_a_cached_file_resolves_to_the_blob_it_links_to(self):
        from phoonnx.downloads import _cached_path
        blob = self.add("model.onnx", 1000)
        path = _cached_path(f"{self.URL}model.onnx")
        self.assertIsNotNone(path)
        self.assertTrue(Path(path).is_symlink())
        self.assertEqual(Path(path).resolve(), blob.resolve())
        self.assertEqual(Path(path).stat().st_size, 1000,
                         "stat must follow the link to the blob, not measure "
                         "the link itself")

    def test_the_weights_sidecar_is_counted_with_its_graph(self):
        # An omnivoice graph is a few MB and its .onnx_data is gigabytes;
        # missing the sidecar is the difference between a budget and a lie.
        from phoonnx.downloads import file_bytes
        self.add("model.onnx", 1000)
        self.add("model.onnx_data", 5000)
        self.assertEqual(file_bytes(f"{self.URL}model.onnx"), 6000)

    def test_only_a_graph_is_read_for_external_data_names(self):
        from phoonnx.downloads import file_bytes
        self.add("voice.bin", 300)
        self.add("model.onnx", 1000)
        with patch("phoonnx.downloads.external_data_locations",
                   return_value=[]) as read:
            self.assertEqual(file_bytes(f"{self.URL}voice.bin", f"{self.URL}model.onnx"), 1300)
        self.assertEqual([Path(call.args[0]).name for call in read.call_args_list], ["model.onnx"])

    def test_a_graph_without_a_sidecar_is_just_the_graph(self):
        from phoonnx.downloads import file_bytes
        self.add("vocoder.onnx", 2000)
        self.assertEqual(file_bytes(f"{self.URL}vocoder.onnx"), 2000)

    def test_the_download_query_form_measures_the_same_file(self):
        from phoonnx.downloads import file_bytes
        self.add("model.onnx", 1000)
        self.add("model.onnx_data", 5000)
        self.assertEqual(file_bytes(f"{self.URL}model.onnx?download=true"),
                         6000)

    def test_a_file_that_was_never_downloaded_measures_zero(self):
        from phoonnx.downloads import _cached_path, file_bytes
        self.assertIsNone(_cached_path(f"{self.URL}absent.onnx"))
        self.assertEqual(file_bytes(f"{self.URL}absent.onnx"), 0)
        self.assertEqual(file_bytes(""), 0)

    def test_never_goes_to_the_network(self):
        # A size question that can start a download, or block on a hub that is
        # slow to answer, is a size question that can hang synthesis.
        from phoonnx.downloads import file_bytes
        with patch("requests.get", side_effect=AssertionError("network!")), \
                patch("requests.head", side_effect=AssertionError("network!")):
            self.assertEqual(file_bytes(f"{self.URL}absent.onnx"), 0)

    def test_every_graph_a_voice_loads_is_summed(self):
        self.add("model.onnx", 1000)
        self.add("model.onnx_data", 5000)
        self.add("vocoder.onnx", 2000)
        self.add("speaker.onnx", 400)
        self.add("aux.onnx", 100)
        info = TTSModelInfo(voice_id="v", lang="en-US",
                            model_url=f"{self.URL}model.onnx",
                            vocoder_url=f"{self.URL}vocoder.onnx",
                            speaker_encoder_url=f"{self.URL}speaker.onnx",
                            aux_model_urls={"extra": f"{self.URL}aux.onnx"})
        self.assertEqual(info.disk_size(), 8500)

    def test_one_file_named_by_two_fields_is_counted_once(self):
        self.add("model.onnx", 1000)
        self.add("model.onnx_data", 5000)
        info = TTSModelInfo(voice_id="v", lang="en-US",
                            model_url=f"{self.URL}model.onnx",
                            vocoder_url=f"{self.URL}model.onnx")
        self.assertEqual(info.disk_size(), 6000)

    def test_a_voice_that_was_never_fetched_measures_zero(self):
        info = TTSModelInfo(voice_id="v", lang="en-US",
                            model_url=f"{self.URL}cold.onnx")
        self.assertEqual(info.disk_size(), 0)

    def test_every_data_file_a_graph_names_is_counted_once(self):
        graph, _, _ = _external_data_graph(["model.onnx_data", "model.onnx_data_1"])
        blob = self.root / "blobs" / "graph-sha"
        blob.write_bytes(graph)
        (self.snapshot / "model.onnx").symlink_to(blob)
        self.add("model.onnx_data", 5000)
        self.add("model.onnx_data_1", 3000)
        # the index entry also names a data file, as the Orpheus entries do
        info = TTSModelInfo(voice_id="v", lang="en-US",
                            model_url=f"{self.URL}model.onnx",
                            aux_model_urls={"lm_weights_path": f"{self.URL}model.onnx_data"})
        self.assertEqual(info.disk_size(), len(graph) + 5000 + 3000)

    def test_two_names_of_one_blob_are_counted_once(self):
        # the hub stores identical files once, as in the magpie voices
        graph, _, _ = _external_data_graph(["audio_embed.onnx_data", "lt_embed.onnx_data"])
        blob = self.root / "blobs" / "graph-sha"
        blob.write_bytes(graph)
        (self.snapshot / "model.onnx").symlink_to(blob)
        shared = self.root / "blobs" / "shared-sha"
        shared.write_bytes(b"x" * 5000)
        for name in ("audio_embed.onnx_data", "lt_embed.onnx_data"):
            (self.snapshot / name).symlink_to(shared)
        info = TTSModelInfo(voice_id="v", lang="en-US", model_url=f"{self.URL}model.onnx")
        self.assertEqual(info.disk_size(), len(graph) + 5000)

    def test_a_voice_hosted_outside_the_hub_is_measured_too(self):
        from phoonnx.downloads import file_bytes
        url = "https://models.example/voice/model.onnx"
        dest = _direct_dir(url)
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "model.onnx").write_bytes(b"x" * 777)
        self.assertEqual(file_bytes(url), 777)
        self.assertEqual(
            TTSModelInfo(voice_id="v", lang="en-US",
                         model_url=url).disk_size(), 777)

    def test_an_empty_off_hub_file_is_not_reported_as_downloaded(self):
        # ``_is_cached`` treats a zero-byte file as absent: an interrupted
        # download leaves one behind, and calling it cached would both skip the
        # refetch and measure a multi-gigabyte voice as free.
        from phoonnx.downloads import _cached_path
        url = "https://models.example/voice/model.onnx"
        dest = _direct_dir(url)
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "model.onnx").write_bytes(b"")
        self.assertIsNone(_cached_path(url))


class TestTheCacheIsReadUnderTheCurrentRepoId(unittest.TestCase):
    """A copy cached under the id a repo had before it moved is not read."""

    BASE = "https://huggingface.co/OpenVoiceOS/phoonnx_pt-PT_miro_unicode/resolve/main"
    URL = f"{BASE}/miro_pt-PT.onnx"
    OLD = "OpenVoiceOS/phoonnx_pt-PT_miro_unicode"
    NEW = "OpenVoiceOS/phoonnx_pt-PT_miro_unicode"

    def setUp(self):
        self._cache = tempfile.TemporaryDirectory()
        self.addCleanup(self._cache.cleanup)
        self.cache = Path(self._cache.name)
        patcher = patch("phoonnx.downloads.HF_HUB_CACHE", self._cache.name)
        self.addCleanup(patcher.stop)
        patcher.start()
        self.missing_online = set()
        self.fetched = patch("phoonnx.downloads.hf_hub_download", side_effect=self._download)
        self.addCleanup(self.fetched.stop)
        self.download = self.fetched.start()

    def _download(self, repo_id, filename, revision, local_files_only=False, **kwargs):
        if repo_id in self.missing_online:
            raise RemoteEntryNotFoundError("404", response=MagicMock(status_code=404))
        return f"/{'cache' if local_files_only else 'fetched'}/{repo_id}/{filename}"

    def cached(self, *repo_ids):
        for repo_id in repo_ids:
            (self.cache / f"models--{repo_id.replace('/', '--')}").mkdir()

    def repo_ids(self):
        return [call.kwargs["repo_id"] for call in self.download.call_args_list]

    def test_a_repo_cached_under_an_earlier_id_is_fetched_under_its_current_id(self):
        self.cached(self.OLD)
        self.assertEqual(_hf_fetch(self.URL), Path(f"/fetched/{self.NEW}/miro_pt-PT.onnx"))

    def test_nothing_cached_uses_the_current_id(self):
        self.assertEqual(_hf_fetch(self.URL), Path(f"/fetched/{self.NEW}/miro_pt-PT.onnx"))

    def test_a_404_is_not_hidden_by_a_copy_under_an_earlier_id(self):
        self.cached(self.OLD)
        self.missing_online = {self.NEW}
        with self.assertRaises(RemoteEntryNotFoundError):
            _hf_fetch(self.URL)

    def test_the_cache_size_question_asks_for_the_current_id(self):
        from phoonnx.downloads import _cached_path
        self.cached(self.OLD)
        self.assertEqual(_cached_path(self.URL), Path(f"/cache/{self.NEW}/miro_pt-PT.onnx"))

    def test_every_file_of_a_voice_is_fetched_under_the_current_id(self):
        self.cached(self.OLD)
        info = TTSModelInfo(voice_id=self.OLD, lang="pt-PT", model_url=self.URL,
                            config_url=f"{self.BASE}/miro_pt-PT.json",
                            aux_model_urls={"lm_weights_path_1": f"{self.BASE}/model.onnx_data_1"})
        info.download_model()
        info.download_aux_models()
        self.assertEqual(self.repo_ids(), [self.NEW] * 3)
        self.assertEqual([call.kwargs["filename"] for call in self.download.call_args_list],
                         ["miro_pt-PT.onnx", "miro_pt-PT.onnx_data", "model.onnx_data_1"])
