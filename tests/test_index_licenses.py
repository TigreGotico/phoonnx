import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import glob  # noqa: E402

from index_licenses import proposal, remap  # noqa: E402
from phoonnx.index_schema import LICENSES  # noqa: E402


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
    def test_each_index_licence_equals_its_report_record(self):
        with open(os.path.join(ROOT, "docs", "data", "index_licenses_report.json")) as f:
            report = json.load(f)
        compared = 0
        for path in glob.glob(os.path.join(ROOT, "phoonnx", "voice_index", "*.json")):
            with open(path, encoding="utf-8") as f:
                for voice_id, entry in json.load(f).items():
                    record = report[voice_id]
                    with self.subTest(voice_id=voice_id):
                        self.assertEqual((entry.get("license"), entry.get("license_source")),
                                         (record["license"], record["license_source"]))
                    compared += 1
        self.assertEqual(compared, len(report))


if __name__ == "__main__":
    unittest.main()
