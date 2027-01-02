"""The voice index names one Hub repo per model, and a file is fetched from that repo."""
import posixpath
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from huggingface_hub.errors import RemoteEntryNotFoundError

from phoonnx import downloads, model_manager
from phoonnx.downloads import HF_URL, _hf_fetch
from tests.index.test_model_manager import _external_data_graph
from tests.index.test_offline_pinned_cache import _Cache

PACKAGE = Path(model_manager.__file__).parent
MMS = "OpenVoiceOS-Model-Exports/vits-abi-mms-graphemes"
OUTETTS = "OpenVoiceOS-Model-Exports/outetts-multi-outeai-0.6b-unicode"


def index_urls():
    urls = set()
    for index_file in (PACKAGE / "voice_index").glob("*.json"):
        # license_source is a model card page, not a file to download.
        urls.update(re.findall(r'(?<!"license_source": )"(https://huggingface\.co/[^"]+)"', index_file.read_text(encoding="utf-8")))
    return urls


def index_url(repo, path):
    [url] = {u for u in index_urls() if HF_URL.match(u)["repo"] == repo and HF_URL.match(u)["path"] == path}
    return url


class TestFetchFromTheModelRepo(unittest.TestCase):

    def test_the_fetch_goes_to_the_model_repo_at_its_own_commit(self):
        with patch.object(downloads, "HF_HUB_CACHE", "/nonexistent-cache"), \
                patch.object(downloads, "hf_hub_download", return_value="/got") as download:
            _hf_fetch(index_url(MMS, "model.onnx"))
        [call] = download.call_args_list
        match = HF_URL.match(index_url(MMS, "model.onnx"))
        self.assertEqual((call.kwargs["repo_id"], call.kwargs["revision"], call.kwargs["filename"]),
                         (MMS, match["rev"], "model.onnx"))

    def test_a_404_from_the_model_repo_is_not_hidden(self):
        with patch.object(downloads, "HF_HUB_CACHE", "/nonexistent-cache"), \
                patch.object(downloads, "hf_hub_download",
                             side_effect=RemoteEntryNotFoundError("404", response=MagicMock(status_code=404))):
            with self.assertRaises(RemoteEntryNotFoundError):
                _hf_fetch(index_url(MMS, "model.onnx"))


class TestAGraphWithExternalData(_Cache):

    def setUp(self):
        super().setUp()
        self.graph, self.data, _ = _external_data_graph(["model.onnx_data"])

    def test_download_model_fetches_the_graph_and_its_data_from_one_repo(self):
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

    def test_a_download_inside_an_open_voice_scope_does_not_open_a_second_one(self):
        info = model_manager.TTSModelInfo(voice_id="outetts/0.6b", lang="en",
                                          model_url=index_url(OUTETTS, "model.onnx"))
        with downloads._voice_scope(info), \
                patch.object(downloads, "_voice_scope", side_effect=AssertionError("second scope")), \
                patch.object(model_manager.TTSModelInfo, "_fetch_onnx", return_value=Path("model.onnx")):
            info.download_model()


class TestTheIndexNamesTheModelRepos(unittest.TestCase):

    def test_every_url_of_a_model_repo_is_pinned_to_one_commit(self):
        commits = {}
        for url in index_urls():
            match = HF_URL.match(url)
            if match["repo"].startswith("OpenVoiceOS-Model-Exports/"):
                commits.setdefault(match["repo"], set()).add(match["rev"])
        self.assertIn(MMS, commits)
        for repo, revs in commits.items():
            with self.subTest(repo=repo):
                [rev] = revs
                self.assertRegex(rev, r"^[0-9a-f]{40}$")

    def test_no_url_is_left_on_a_mirror_folder_that_has_a_repo(self):
        left = [url for url in index_urls() if HF_URL.match(url)["repo"].startswith("Phoonnx/phoonnx-")]
        self.assertEqual(left, [])


if __name__ == "__main__":
    unittest.main()
