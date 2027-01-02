"""The voice index names one Hub repo per model, and a voice cached from the shared mirror repo still loads."""
import json
import posixpath
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from huggingface_hub.errors import LocalEntryNotFoundError, RemoteEntryNotFoundError, RepositoryNotFoundError

from phoonnx import downloads, model_manager
from phoonnx.downloads import HF_URL, _hf_fetch
from tests.index.test_model_manager import _external_data_graph
from tests.index.test_offline_pinned_cache import _Cache

PACKAGE = Path(model_manager.__file__).parent
SPLIT = json.loads((PACKAGE / "split_repos.json").read_text(encoding="utf-8"))
MMS = "OpenVoiceOS-Model-Exports/vits-abi-mms-graphemes"
OUTETTS = "OpenVoiceOS-Model-Exports/outetts-multi-outeai-0.6b-unicode"
MIRROR_MMS = SPLIT[MMS]["from"]
FOLDER = SPLIT[MMS]["folder"]
PINNED = "a" * 40
RAPIDO = "OpenVoiceOS-Model-Exports/rapido-pt_br-edwixx-graphemes"
RAPIDO_INT8 = ("model_int8.onnx", "config.json", "text_encoder.onnx", "aligner.onnx", "decoder.onnx")
VOCOS = "OpenVoiceOS-Model-Exports/vocos-multi-alvocat-22khz"


def index_urls():
    urls = set()
    for index_file in (PACKAGE / "voice_index").glob("*.json"):
        # license_source is a model card page, not a file to download.
        urls.update(re.findall(r'(?<!"license_source": )"(https://huggingface\.co/[^"]+)"', index_file.read_text(encoding="utf-8")))
    return urls


def index_url(repo, path):
    [url] = {u for u in index_urls() if HF_URL.match(u)["repo"] == repo and HF_URL.match(u)["path"] == path}
    return url


class TestCacheFromTheMirror(_Cache):
    """The cache holds the mirror repo at a commit other than the per-model repo's, as a device that loaded
    the voice before the split does."""

    def test_a_voice_cached_from_the_mirror_loads_offline_from_the_mirror_folder(self):
        self.snapshot(PINNED, {f"{FOLDER}/model.onnx": b"graph"}, mtime=1000, repo=MIRROR_MMS)
        path = _hf_fetch(index_url(MMS, "model.onnx"))
        self.assertEqual(path.read_bytes(), b"graph")
        self.assertIn(f"models--{MIRROR_MMS.replace('/', '--')}", str(path))

    def test_a_cache_under_the_phoonnx_family_id_still_routes(self):
        self.assertEqual(MIRROR_MMS, "Phoonnx/phoonnx-mms")
        self.snapshot(PINNED, {f"{FOLDER}/model.onnx": b"graph"}, mtime=1000, repo="Phoonnx/phoonnx-mms")
        path = _hf_fetch(index_url(MMS, "model.onnx"))
        self.assertEqual(path.read_bytes(), b"graph")
        self.assertIn("models--Phoonnx--phoonnx-mms", str(path))

    def test_the_mirror_commit_in_the_table_is_the_one_asked_for(self):
        self.snapshot(SPLIT[MMS]["rev"], {f"{FOLDER}/model.onnx": b"pinned"}, mtime=1000, repo=MIRROR_MMS)
        self.snapshot(PINNED, {f"{FOLDER}/model.onnx": b"newer"}, mtime=2000, repo=MIRROR_MMS)
        self.assertEqual(_hf_fetch(index_url(MMS, "model.onnx")).read_bytes(), b"pinned")
        self.assertEqual(self.warnings(), [])

    def test_a_mirror_cached_under_its_openvoiceos_id_is_not_read(self):
        old_mirror = "OpenVoiceOS/" + MIRROR_MMS.split("/", 1)[1]
        self.snapshot(PINNED, {f"{FOLDER}/model.onnx": b"graph"}, mtime=1000, repo=old_mirror)
        with self.assertRaises(LocalEntryNotFoundError):
            _hf_fetch(index_url(MMS, "model.onnx"))

    def test_a_file_from_outside_the_folder_keeps_its_mirror_path(self):
        shared = "speakers/en-female-1-neutral.json"
        self.assertIn(shared, SPLIT[OUTETTS]["kept"])
        mirror = SPLIT[OUTETTS]["from"]
        self.snapshot(PINNED, {shared: b"speaker", f"{SPLIT[OUTETTS]['folder']}/model.onnx": b"graph"},
                      mtime=1000, repo=mirror)
        self.assertEqual(_hf_fetch(index_url(OUTETTS, shared)).read_bytes(), b"speaker")
        self.assertEqual(_hf_fetch(index_url(OUTETTS, "model.onnx")).read_bytes(), b"graph")

    def test_a_voice_load_takes_every_file_through_the_mirror(self):
        files = {f"{FOLDER}/model.onnx": b"graph", f"{FOLDER}/config.json": b"{}"}
        self.snapshot(PINNED, files, mtime=1000, repo=MIRROR_MMS)
        info = model_manager.TTSModelInfo(voice_id="mms/abi", lang="abi",
                                          model_url=index_url(MMS, "model.onnx"),
                                          config_url=index_url(MMS, "config.json"))
        with downloads._voice_scope(info):
            paths = [_hf_fetch(info.model_url), _hf_fetch(info.config_url)]
        self.assertEqual([p.read_bytes() for p in paths], [b"graph", b"{}"])
        for path in paths:
            self.assertIn(f"models--{MIRROR_MMS.replace('/', '--')}/snapshots/{PINNED}/{FOLDER}/", str(path))

    def test_a_cache_without_the_mirror_does_not_reach_for_it(self):
        self.snapshot(PINNED, {f"{FOLDER}/model.onnx": b"graph"}, mtime=1000, repo="Phoonnx/phoonnx-other")
        with self.assertRaises(LocalEntryNotFoundError):
            _hf_fetch(index_url(MMS, "model.onnx"))


class TestFetchWithoutTheMirrorCache(unittest.TestCase):

    def test_the_fetch_goes_to_the_model_repo_at_its_own_commit(self):
        with patch.object(downloads, "HF_HUB_CACHE", "/nonexistent-cache"), \
                patch.object(downloads, "hf_hub_download", return_value="/got") as download:
            _hf_fetch(index_url(MMS, "model.onnx"))
        [call] = download.call_args_list
        match = HF_URL.match(index_url(MMS, "model.onnx"))
        self.assertEqual((call.kwargs["repo_id"], call.kwargs["revision"], call.kwargs["filename"]),
                         (MMS, match["rev"], "model.onnx"))
        self.assertNotEqual(match["rev"], SPLIT[MMS]["rev"])

    def test_a_404_from_the_model_repo_is_not_hidden(self):
        with patch.object(downloads, "HF_HUB_CACHE", "/nonexistent-cache"), \
                patch.object(downloads, "hf_hub_download",
                             side_effect=RemoteEntryNotFoundError("404", response=MagicMock(status_code=404))):
            with self.assertRaises(RemoteEntryNotFoundError):
                _hf_fetch(index_url(MMS, "model.onnx"))


def _gone(repo_id, **kwargs):
    """A hub whose mirror repos are deleted: every mirror id answers repository not found."""
    if repo_id.split("/", 1)[1].startswith("phoonnx-"):
        raise RepositoryNotFoundError("gone", response=MagicMock(status_code=401))
    return f"/hub/{repo_id}/{kwargs['revision']}/{kwargs['filename']}"


def _rapido_int8():
    urls = {name: index_url(RAPIDO, name) for name in RAPIDO_INT8}
    return model_manager.TTSModelInfo(
        voice_id="edwixx/pt-BR-rapido", lang="pt-BR", model_url=urls["model_int8.onnx"],
        config_url=urls["config.json"],
        aux_model_urls={name: urls[name] for name in RAPIDO_INT8[2:]})


class TestAVoiceTheMirrorServedFromAnotherFolder(_Cache):
    """A per-model repo whose files a voice cached from a second mirror folder."""

    def test_rapido_int8_cached_from_the_int8_folder_loads_offline(self):
        mirror = SPLIT[RAPIDO]["from"]
        self.snapshot(PINNED, {f"edwixx__rapido-tts-int8/{name}": name.encode() for name in
                               ("model.onnx", *RAPIDO_INT8[1:])}, mtime=1000, repo=mirror)
        info = _rapido_int8()
        with downloads._voice_scope(info):
            graph = _hf_fetch(info.model_url)
            aux = [_hf_fetch(url) for url in info.aux_model_urls.values()]
        self.assertEqual(graph.read_bytes(), b"model.onnx")
        self.assertEqual(sorted(path.read_bytes() for path in aux),
                         sorted(name.encode() for name in RAPIDO_INT8[2:]))

    def test_rapido_int8_with_only_the_fp32_folder_cached_comes_from_its_repo(self):
        mirror = SPLIT[RAPIDO]["from"]
        self.snapshot(PINNED, {f"edwixx__rapido-tts/{name}": b"fp32" for name in
                               ("model.onnx", *RAPIDO_INT8[1:])}, mtime=1000, repo=mirror)
        info = _rapido_int8()
        with patch.object(downloads, "hf_hub_download", side_effect=_gone) as download, \
                downloads._voice_scope(info):
            _hf_fetch(info.model_url)
        [call] = download.call_args_list
        self.assertEqual((call.kwargs["repo_id"], call.kwargs["filename"]), (RAPIDO, "model_int8.onnx"))

    def test_the_merged_vocoder_cached_from_its_other_folder_loads_offline(self):
        mirror = SPLIT[VOCOS]["from"]
        self.snapshot(PINNED, {"alvocat-vocos-22khz/model.onnx": b"vocos",
                               "alvocat-vocos-22khz/vocoder.json": b"{}"}, mtime=1000, repo=mirror)
        self.assertEqual(_hf_fetch(index_url(VOCOS, "model.onnx")).read_bytes(), b"vocos")
        self.assertEqual(_hf_fetch(index_url(VOCOS, "vocoder.json")).read_bytes(), b"{}")


MIXER = "OpenVoiceOS-Model-Exports/mixertts-en_us-ljspeech-{}-espeak"


class TestAnLjspeechMixerVoiceCachedFromTheMirror(_Cache):
    """The mirror holds configs with no punctuation, so no LJSpeech Mixer repo routes to it."""

    def test_the_config_comes_from_the_model_repo(self):
        for size in ("80", "128", "384"):
            repo = MIXER.format(size)
            with self.subTest(repo=repo):
                files = {f"ljspeech-{size}/model.onnx": b"graph", f"ljspeech-{size}/config.json": b"mirror"}
                self.snapshot("1dea7b69a8429dc1b7b51d51ccbc86ee6a9473f5", files, mtime=1000,
                              repo="Phoonnx/phoonnx-mixertts")
                match = HF_URL.match(index_url(repo, "config.json"))
                self.snapshot(match["rev"], {"config.json": b"own"}, mtime=1000, repo=repo)
                self.assertEqual(_hf_fetch(index_url(repo, "config.json")).read_bytes(), b"own")


class TestAfterTheMirrorIsDeleted(_Cache):
    """Online, with every mirror repo deleted from the hub."""

    def setUp(self):
        super().setUp()
        patch.object(downloads.hub_constants, "HF_HUB_OFFLINE", False).start()

    def test_a_voice_the_cache_never_held_comes_from_its_own_repo(self):
        self.snapshot(PINNED, {f"{SPLIT['OpenVoiceOS-Model-Exports/vits-ace-mms-graphemes']['folder']}/model.onnx": b"x"},
                      mtime=1000, repo=MIRROR_MMS)
        with patch.object(downloads, "hf_hub_download", side_effect=_gone) as download:
            _hf_fetch(index_url(MMS, "model.onnx"))
        [call] = download.call_args_list
        self.assertEqual(call.kwargs["repo_id"], MMS)

    def test_a_voice_cached_at_an_older_mirror_commit_loads_from_the_cache(self):
        self.snapshot(PINNED, {f"{FOLDER}/model.onnx": b"graph"}, mtime=1000, repo=MIRROR_MMS)
        with patch.object(downloads, "hf_hub_download", side_effect=_gone):
            path = _hf_fetch(index_url(MMS, "model.onnx"))
        self.assertEqual(path.read_bytes(), b"graph")


COQUI_GRUUT = {
    "fastpitch-en_us-ljspeech-gruut": ("fastpitch", "coqui-ljspeech-fastpitch"),
    "fastpitch-en_us-ljspeech_speedyspeech-gruut": ("fastpitch", "coqui-ljspeech-speedyspeech"),
    "fastpitch-en_us-vctk-gruut": ("fastpitch", "coqui-vctk-fastpitch"),
    "glowtts-en_us-ljspeech-coqui-gruut": ("glowtts", "coqui-en-ljspeech-glow-tts"),
    "vits-de-thorsten-gruut": ("coqui-vits", "de-thorsten-vits"),
}


class TestACoquiGruutVoiceCachedFromTheMirror(_Cache):
    """The mirrors hold configs that give the stress marks ids, so no Coqui gruut repo routes to one."""

    def test_the_config_comes_from_the_model_repo(self):
        for name, (family, folder) in COQUI_GRUUT.items():
            repo = f"OpenVoiceOS-Model-Exports/{name}"
            with self.subTest(repo=repo):
                files = {f"{folder}/model.onnx": b"graph", f"{folder}/config.json": b"mirror"}
                self.snapshot(PINNED, files, mtime=1000, repo=f"Phoonnx/phoonnx-{family}")
                match = HF_URL.match(index_url(repo, "config.json"))
                self.snapshot(match["rev"], {"config.json": b"own"}, mtime=1000, repo=repo)
                self.assertEqual(_hf_fetch(index_url(repo, "config.json")).read_bytes(), b"own")


class TestAGraphWhoseWeightsWereCutOff(_Cache):
    """The cache holds a mirror graph but not the external data it names, as after an interrupted download."""

    def setUp(self):
        super().setUp()
        patch.object(downloads.hub_constants, "HF_HUB_OFFLINE", False).start()
        self.graph, self.data, _ = _external_data_graph(["model.onnx_data"])
        self.folder = SPLIT[OUTETTS]["folder"]
        self.mirror = SPLIT[OUTETTS]["from"]

    def test_the_voice_does_not_route_through_the_mirror(self):
        self.snapshot(PINNED, {f"{self.folder}/model.onnx": self.graph}, mtime=1000, repo=self.mirror)
        self.assertIsNone(downloads._mirror_route(OUTETTS, {"model.onnx"}))
        with patch.object(downloads, "hf_hub_download", side_effect=_gone) as download:
            _hf_fetch(index_url(OUTETTS, "model.onnx"))
        [call] = download.call_args_list
        self.assertEqual((call.kwargs["repo_id"], call.kwargs["filename"]), (OUTETTS, "model.onnx"))

    def test_a_graph_with_its_data_still_routes_through_the_mirror(self):
        self.snapshot(PINNED, {f"{self.folder}/model.onnx": self.graph,
                               f"{self.folder}/model.onnx_data": self.data["model.onnx_data"]},
                      mtime=1000, repo=self.mirror)
        route = downloads._mirror_route(OUTETTS, {"model.onnx"})
        self.assertEqual(route[:3], (self.mirror, SPLIT[OUTETTS]["rev"], self.folder))
        with patch.object(downloads, "hf_hub_download", side_effect=_gone):
            self.assertEqual(_hf_fetch(index_url(OUTETTS, "model.onnx")).read_bytes(), self.graph)

    def test_a_partial_snapshot_at_the_table_commit_is_not_rescued_by_an_older_one(self):
        self.snapshot(SPLIT[OUTETTS]["rev"], {f"{self.folder}/model.onnx": self.graph},
                      mtime=2000, repo=self.mirror)
        self.snapshot(PINNED, {f"{self.folder}/model.onnx": self.graph,
                               f"{self.folder}/model.onnx_data": self.data["model.onnx_data"]},
                      mtime=1000, repo=self.mirror)
        self.assertIsNone(downloads._mirror_route(OUTETTS, {"model.onnx"}))
        with patch.object(downloads, "hf_hub_download", side_effect=_gone) as download:
            _hf_fetch(index_url(OUTETTS, "model.onnx"))
        [call] = download.call_args_list
        self.assertEqual((call.kwargs["repo_id"], call.kwargs["filename"]), (OUTETTS, "model.onnx"))

    def test_a_voice_missing_one_file_at_the_table_commit_is_not_rescued_by_an_older_one(self):
        files = {f"{self.folder}/model.onnx": self.graph,
                 f"{self.folder}/model.onnx_data": self.data["model.onnx_data"]}
        self.snapshot(SPLIT[OUTETTS]["rev"], files, mtime=2000, repo=self.mirror)
        self.snapshot(PINNED, {**files, f"{self.folder}/tokenizer.json": b"{}"}, mtime=1000, repo=self.mirror)
        self.assertIsNone(downloads._mirror_route(OUTETTS, {"model.onnx", "tokenizer.json"}))

    def test_download_model_fetches_the_graph_and_its_data_from_one_repo(self):
        """Outside a load, the data file must not take the older snapshot's route while its graph does not."""
        self.snapshot(SPLIT[OUTETTS]["rev"], {f"{self.folder}/model.onnx": self.graph}, mtime=2000, repo=self.mirror)
        self.snapshot(PINNED, {f"{self.folder}/model.onnx": self.graph,
                               f"{self.folder}/model.onnx_data": self.data["model.onnx_data"]},
                      mtime=1000, repo=self.mirror)
        served = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (served / "model.onnx").write_bytes(self.graph)
        (served / "model.onnx_data").write_bytes(self.data["model.onnx_data"])
        repos = []

        def download(repo_id, filename, **kwargs):
            repos.append(repo_id)
            return str(served / posixpath.basename(filename))

        info = model_manager.TTSModelInfo(voice_id="outetts/0.6b", lang="en",
                                          model_url=index_url(OUTETTS, "model.onnx"))
        with patch.object(downloads, "hf_hub_download", side_effect=download):
            info.download_model()
        self.assertEqual(repos, [OUTETTS, OUTETTS])

    def test_a_table_commit_snapshot_of_another_model_does_not_hide_an_older_full_one(self):
        self.snapshot(SPLIT[OUTETTS]["rev"], {"another-model/model.onnx": b"x"}, mtime=2000, repo=self.mirror)
        self.snapshot(PINNED, {f"{self.folder}/model.onnx": self.graph,
                               f"{self.folder}/model.onnx_data": self.data["model.onnx_data"]},
                      mtime=1000, repo=self.mirror)
        self.assertEqual(downloads._mirror_route(OUTETTS, {"model.onnx"})[:2],
                         (self.mirror, SPLIT[OUTETTS]["rev"]))

    def test_a_download_inside_an_open_voice_scope_keeps_its_routes(self):
        info = model_manager.TTSModelInfo(voice_id="outetts/0.6b", lang="en",
                                          model_url=index_url(OUTETTS, "model.onnx"))
        with downloads._voice_scope(info), \
                patch.object(downloads, "_voice_scope", side_effect=AssertionError("second scope")), \
                patch.object(model_manager.TTSModelInfo, "_fetch_onnx", return_value=Path("model.onnx")):
            info.download_model()

    def test_a_scope_that_fails_to_open_leaves_no_voice_behind(self):
        info = model_manager.TTSModelInfo(voice_id="outetts/0.6b", lang="en",
                                          model_url=index_url(OUTETTS, "model.onnx"))
        with patch.object(downloads, "fetch_source", side_effect=OSError("disk")), \
                self.assertRaises(OSError):
            with downloads._voice_scope(info):
                pass
        self.assertIsNone(downloads._VOICE_INFO.get())
        self.assertIsNone(downloads._VOICE_ROUTES.get())


class TestTheIndexNamesTheModelRepos(unittest.TestCase):

    def test_every_table_entry_names_its_mirror_folder_and_commit(self):
        for repo, entry in SPLIT.items():
            with self.subTest(repo=repo):
                self.assertRegex(entry["rev"], r"^[0-9a-f]{40}$")
                self.assertTrue(entry["from"].startswith("Phoonnx/phoonnx-"))
                self.assertTrue(entry["folder"])

    def test_every_url_of_a_model_repo_is_pinned_to_one_commit(self):
        commits = {}
        for url in index_urls():
            match = HF_URL.match(url)
            if match["repo"] in SPLIT:
                commits.setdefault(match["repo"], set()).add(match["rev"])
        self.assertEqual(set(commits), set(SPLIT))
        for repo, revs in commits.items():
            with self.subTest(repo=repo):
                [rev] = revs
                self.assertRegex(rev, r"^[0-9a-f]{40}$")

    def test_no_url_is_left_on_a_mirror_folder_that_has_a_repo(self):
        folders = {(entry["from"], entry["folder"]) for entry in SPLIT.values()}
        left = [url for url in index_urls()
                if (HF_URL.match(url)["repo"], HF_URL.match(url)["path"].split("/", 1)[0]) in folders]
        self.assertEqual(left, [])


if __name__ == "__main__":
    unittest.main()
