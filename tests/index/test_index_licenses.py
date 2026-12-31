import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import glob  # noqa: E402

import index_licenses  # noqa: E402
from index_licenses import REPO, proposal, remap  # noqa: E402
from phoonnx.index_schema import LICENSES  # noqa: E402

#: Index entries whose licence source is not the model card of their repo.
OTHER_SOURCES = {
    "TigreGotico/phoonnx_kab_male_matoub":
        "https://huggingface.co/agbalu/Matoub-82M/blob/3d00056f3663d4d1d364e9b12c21230685a0ba9a/README.md",
}


class TestProposal(unittest.TestCase):
    def test_a_known_tag_maps_to_its_spdx_id(self):
        api = {"cardData": {"license": "apache-2.0"}, "tags": ["license:apache-2.0"]}
        self.assertEqual(proposal(api), {"license": "Apache-2.0", "raw_tag": "apache-2.0"})

    def test_an_unknown_tag_gives_other_and_keeps_the_raw_tag(self):
        api = {"cardData": {"license": "openrail"}}
        self.assertEqual(proposal(api), {"license": "other", "raw_tag": "openrail"})

    def test_the_tag_other_gives_other(self):
        self.assertEqual(proposal({"cardData": {"license": "other"}}),
                         {"license": "other", "raw_tag": "other"})

    def test_no_tag_gives_no_proposal(self):
        self.assertIsNone(proposal({"cardData": {}, "tags": ["onnx"]}))
        self.assertIsNone(proposal({}))

    def test_a_tag_in_tags_only_is_read(self):
        api = {"tags": ["onnx", "license:cc-by-nc-4.0"]}
        self.assertEqual(proposal(api), {"license": "CC-BY-NC-4.0", "raw_tag": "cc-by-nc-4.0"})


class TestReport(unittest.TestCase):
    def test_every_proposed_license_is_allowed(self):
        with open(os.path.join(ROOT, "docs", "data", "index_licenses_report.json")) as f:
            report = json.load(f)
        proposed = [r["license"] for r in report.values() if r["license"] is not None]
        self.assertTrue(proposed)
        self.assertEqual(sorted(set(proposed) - LICENSES), [])


class TestRemap(unittest.TestCase):
    def test_remap_uses_the_current_map(self):
        report = {
            "a": {"license": "other", "raw_tag": "cc-by-3.0"},
            "b": {"license": "other", "raw_tag": "openrail"},
            "c": {"license": None, "raw_tag": None},
        }
        self.assertEqual({k: r["license"] for k, r in remap(report).items()},
                         {"a": "CC-BY-3.0", "b": "other", "c": None})


class TestIndexMatchesReport(unittest.TestCase):
    def setUp(self):
        with open(os.path.join(ROOT, "docs", "data", "index_licenses_report.json")) as f:
            self.report = json.load(f)
        self.entries = {}
        for path in sorted(glob.glob(os.path.join(ROOT, "phoonnx", "voice_index", "*.json"))):
            with open(path, encoding="utf-8") as f:
                entries = json.load(f)
            # A voice id in two files would hide one of its entries from the checks.
            self.assertEqual(sorted(set(entries) & set(self.entries)), [], path)
            self.entries.update(entries)
        self.repos = {v: REPO.match(e["model_url"]).group(1) for v, e in self.entries.items()}

    def test_the_report_has_one_record_for_each_index_repo(self):
        self.assertEqual(sorted(self.report), sorted(set(self.repos.values())))

    def test_each_index_licence_equals_the_record_of_its_repo(self):
        self.assertTrue(self.entries)
        for voice_id, entry in self.entries.items():
            repo = self.repos[voice_id]
            license = self.report[repo]["license"]
            source = OTHER_SOURCES.get(voice_id, f"https://huggingface.co/{repo}" if license else None)
            with self.subTest(voice_id=voice_id):
                self.assertEqual((entry.get("license"), entry.get("license_source")), (license, source))


class TestReportAndApply(unittest.TestCase):
    def test_a_report_by_repo_gives_each_entry_its_licence(self):
        def entry(repo):
            return {"model_url": f"https://huggingface.co/{repo}/resolve/main/model.onnx"}

        answers = {"org/a": ({"cardData": {"license": "mit"}}, None), "org/b": (None, "HTTP 404")}
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, "phoonnx", "voice_index"))
            index = os.path.join(root, "phoonnx", "voice_index", "x.json")
            report = os.path.join(root, "report.json")
            with open(index, "w", encoding="utf-8") as f:
                json.dump({"v1": entry("org/a"), "v2": entry("org/a"), "v3": entry("org/b")}, f, indent=2)
            with patch.object(index_licenses, "ROOT", root), \
                    patch.object(index_licenses, "REPORT", report), \
                    patch.object(index_licenses, "fetch", answers.__getitem__):
                index_licenses.main()
                with open(report) as f:
                    self.assertEqual(json.load(f), {
                        "org/a": {"license": "MIT", "raw_tag": "mit", "reason": None},
                        "org/b": {"license": None, "raw_tag": None, "reason": "HTTP 404"},
                    })
                index_licenses.apply()
            with open(index, encoding="utf-8") as f:
                applied = json.load(f)
        self.assertEqual({v: (e.get("license"), e.get("license_source")) for v, e in applied.items()},
                         {"v1": ("MIT", "https://huggingface.co/org/a"),
                          "v2": ("MIT", "https://huggingface.co/org/a"),
                          "v3": (None, None)})


if __name__ == "__main__":
    unittest.main()
