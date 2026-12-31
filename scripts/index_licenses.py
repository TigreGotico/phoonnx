"""Propose a licence for each voice index entry from the Hub model card tag.

usage: python scripts/index_licenses.py [--remap | --apply]

With no option it reads phoonnx/voice_index/*.json, asks the Hub API once per
model repo and writes docs/data/index_licenses_report.json, one record per repo.
--remap computes each report ``license`` again from its ``raw_tag``.
--apply writes ``license`` and ``license_source`` from the report into the
index entries that have a proposal and no ``license``. ``license_source`` is the
model card URL of the entry's repo.
"""
import glob
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from phoonnx.index_schema import LICENSES  # noqa: E402

REPORT = os.path.join(ROOT, "docs", "data", "index_licenses_report.json")
REPO = re.compile(r"^https://huggingface\.co/([^/]+/[^/]+)/resolve/")

#: Hub licence tag -> allowed index value. Any other tag gives "other".
HUB_TO_SPDX = {
    "mit": "MIT",
    "apache-2.0": "Apache-2.0",
    "gpl-3.0": "GPL-3.0-only",
    "lgpl-3.0": "LGPL-3.0-only",
    "bsd-3-clause": "BSD-3-Clause",
    "cc0-1.0": "CC0-1.0",
    "cc-by-4.0": "CC-BY-4.0",
    "cc-by-nc-4.0": "CC-BY-NC-4.0",
    "cc-by-sa-4.0": "CC-BY-SA-4.0",
    "cc-by-nc-sa-4.0": "CC-BY-NC-SA-4.0",
    "cc-by-nc-nd-4.0": "CC-BY-NC-ND-4.0",
    "unlicense": "Unlicense",
    "cc-by-3.0": "CC-BY-3.0",
    "gpl-2.0": "GPL-2.0-only",
}
assert set(HUB_TO_SPDX.values()) <= LICENSES


def proposal(api):
    """The proposed licence for one Hub API model JSON, or None with no tag."""
    tag = (api.get("cardData") or {}).get("license")
    if isinstance(tag, list):  # the card metadata allows a list of licences
        tag = ",".join(tag)
    if not tag:
        tag = next((t[len("license:"):] for t in api.get("tags", []) if t.startswith("license:")), None)
    if not tag:
        return None
    return {"license": HUB_TO_SPDX.get(tag, "other"), "raw_tag": tag}


def fetch(repo):
    """(api JSON, None) or (None, reason) for one Hub repo."""
    url = f"https://huggingface.co/api/models/{repo}"
    retried = False
    while True:
        try:
            with urllib.request.urlopen(url, timeout=20) as r:
                return json.load(r), None
        except urllib.error.HTTPError as e:
            if e.code != 429:
                return None, f"HTTP {e.code}"
            # The API allows 500 calls per 300 s window; the RateLimit header
            # holds the seconds left in it as "t=<n>".
            wait = re.search(r"t=(\d+)", e.headers.get("RateLimit", ""))
            time.sleep(int(wait.group(1)) + 1 if wait else 60)
        except (urllib.error.URLError, TimeoutError) as e:
            if retried:
                return None, f"network error: {e}"
            retried = True


def write_report(report):
    with open(REPORT, "w") as f:
        json.dump(report, f, indent=1, sort_keys=True, ensure_ascii=False)
        f.write("\n")


def remap(report):
    """Set ``license`` of each record with a ``raw_tag`` from the current map."""
    for record in report.values():
        if record["raw_tag"]:
            record["license"] = HUB_TO_SPDX.get(record["raw_tag"], "other")
    return report


def add_licence_keys(text, entries, proposals, indent):
    """``text`` of one index file with two keys added at the end of each entry.

    The edit is on the text, so the file keeps its own layout.
    ``entries`` is the parsed file, ``proposals`` maps voice id to the two values.
    """
    lines = text.split("\n")
    closers = [i for i, line in enumerate(lines) if re.fullmatch(" " * indent + r"\},?", line)]
    assert len(closers) == len(entries)
    for i, voice_id in reversed(list(zip(closers, entries))):
        record = proposals.get(voice_id)
        if record is None:
            continue
        pad = " " * 2 * indent
        lines[i - 1] += ","
        lines[i:i] = [f'{pad}"license": {json.dumps(record["license"])},',
                      f'{pad}"license_source": {json.dumps(record["license_source"])}']
    return "\n".join(lines)


def apply():
    with open(REPORT) as f:
        report = json.load(f)
    seen = written = 0
    for path in sorted(glob.glob(os.path.join(ROOT, "phoonnx", "voice_index", "*.json"))):
        with open(path, encoding="utf-8") as f:
            text = f.read()
        entries = json.loads(text)
        seen += len(entries)
        proposals = {}
        for voice_id, entry in entries.items():
            if "license" in entry:
                print(f"keeps its license: {voice_id} {entry['license']}")
                continue
            repo = REPO.match(entry["model_url"]).group(1)
            if report[repo]["license"] is not None:
                proposals[voice_id] = {"license": report[repo]["license"],
                                       "license_source": f"https://huggingface.co/{repo}"}
        if proposals:
            indent = len(text.split("\n")[1]) - len(text.split("\n")[1].lstrip(" "))
            with open(path, "w", encoding="utf-8") as f:
                f.write(add_licence_keys(text, entries, proposals, indent))
            written += len(proposals)
    print(f"entries in {seen}, written {written}, skipped {seen - written}")


def main():
    entries = []  # the repo of each index entry
    for path in sorted(glob.glob(os.path.join(ROOT, "phoonnx", "voice_index", "*.json"))):
        with open(path) as f:
            for entry in json.load(f).values():
                entries.append(REPO.match(entry["model_url"]).group(1))
    repos = sorted(set(entries))
    with ThreadPoolExecutor(8) as pool:
        answers = dict(zip(repos, pool.map(fetch, repos)))

    report = {}
    for repo in repos:
        api, reason = answers[repo]
        found = proposal(api) if api else None
        report[repo] = {
            "license": found and found["license"],
            "raw_tag": found and found["raw_tag"],
            "reason": None if found else (reason or "no tag"),
        }
    write_report(report)

    proposed = sum(report[repo]["license"] is not None for repo in entries)
    print(f"entries in {len(entries)}, proposed {proposed}, no tag {len(entries) - proposed}")
    print(f"repos in {len(repos)}, answered {sum(a[0] is not None for a in answers.values())}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--remap"]:
        with open(REPORT) as f:
            write_report(remap(json.load(f)))
    elif sys.argv[1:] == ["--apply"]:
        apply()
    else:
        main()
