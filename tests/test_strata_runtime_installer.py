"""Exercise the installer with fake release metadata and tiny local archives."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest import mock
import zipfile

import requests
import media_caption_strata as strata


LATEST = "v0.2.44"
PREVIOUS = "v0.2.42"
BASE = strata.RELEASE_DOWNLOAD
CONTROL = "strata-control-0.1.94-windows-x86_64.zip"
ENGINE = "strata-q4-lite-0.1.94-windows-x86_64-cuda-cuda13.tar.gz"
NEW_CONTROL = "strata-control-0.1.96-windows-x86_64.zip"
NEW_ENGINE = "strata-nemochonk-0.1.96-windows-x86_64-cuda-cuda13.tar.gz"


def make_archives():
    control = io.BytesIO()
    with zipfile.ZipFile(control, "w") as archive:
        archive.writestr("strata_control/__init__.py", "")
        archive.writestr("python/python.exe", "fake python")
    engine = io.BytesIO()
    with tarfile.open(fileobj=engine, mode="w:gz") as archive:
        data = b"fake exe"
        info = tarfile.TarInfo("strata-q4-lite.exe")
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))
    return {CONTROL: control.getvalue(), ENGINE: engine.getvalue()}


class FakeSession:
    def __init__(self, *, rate_limited=False, historical_ref=True, latest_complete=False, older_available=True):
        self.headers = {}
        self.calls = []
        self.routes = {}
        self.archives = make_archives()
        self.latest_complete = latest_complete
        self.add_release(PREVIOUS, [CONTROL, ENGINE], self.archives, available=older_available)
        if latest_complete:
            self.latest = self.add_release(LATEST, [CONTROL, ENGINE], self.archives)
        else:
            self.latest = self.add_release(LATEST, [NEW_CONTROL, NEW_ENGINE], {})
            if historical_ref:
                self.routes[BASE + LATEST + "/strata-feed.json"].json.return_value["shape_engines"]["packages"].append(
                    {"url": BASE + PREVIOUS + "/" + ENGINE, "size": len(self.archives[ENGINE])})
        self.routes[strata.RELEASE_API] = self.response(status=403) if rate_limited else self.response(payload=self.latest)
        self.routes["https://github.com/Niko1221/Strata/releases/latest"] = self.response(
            url="https://github.com/Niko1221/Strata/releases/tag/" + LATEST)
        intermediate = self.add_release("v0.2.43", [NEW_CONTROL, NEW_ENGINE], {})
        self.routes[strata.RELEASES_API] = self.response(payload=[self.latest, intermediate, self.previous])

    @staticmethod
    def response(*, status=200, payload=None, body=b"", url=""):
        response = mock.MagicMock(status_code=status, url=url, text=body.decode("utf-8", errors="replace"))
        response.json.return_value = payload
        response.iter_content.return_value = iter([body])
        response.__enter__.return_value = response
        if status >= 400:
            response.raise_for_status.side_effect = requests.HTTPError(str(status))
        return response

    def add_release(self, tag, names, archives, *, available=True):
        base = BASE + tag + "/"
        packages = [{"url": name, "size": len(archives.get(name, b"not needed")),
                     "sha256": hashlib.sha256(archives.get(name, b"not needed")).hexdigest()} for name in names]
        feed = {"control": {"packages": packages[:1]}, "shape_engines": {"packages": packages[1:]}}
        self.routes[base + "strata-feed.json"] = self.response(payload=feed, status=200 if available else 404)
        sums = "\n".join(f"{hashlib.sha256(data).hexdigest()}  {name}" for name, data in archives.items())
        self.routes[base + "SHA256SUMS.txt"] = self.response(body=sums.encode())
        for name, data in archives.items():
            self.routes[base + name] = self.response(body=data)
        release = {"tag_name": tag, "draft": False, "prerelease": False, "assets": [
            {"name": item["url"], "browser_download_url": base + item["url"], "size": item["size"]} for item in packages
        ] + [{"name": "SHA256SUMS.txt", "browser_download_url": base + "SHA256SUMS.txt"},
             {"name": "strata-feed.json", "browser_download_url": base + "strata-feed.json"}]}
        if tag == PREVIOUS:
            self.previous = release
        return release

    def get(self, url, **kwargs):
        self.calls.append(url)
        return self.routes[url]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


class InstallerTests(unittest.TestCase):
    def install(self, session, root):
        with mock.patch.object(strata.requests, "Session", return_value=session):
            return strata.install_latest_runtime(root)

    def test_current_release_without_qwen_uses_previous_release_end_to_end(self):
        for rate_limited in (False, True):
            with self.subTest(rate_limited=rate_limited), tempfile.TemporaryDirectory() as directory:
                session = FakeSession(rate_limited=rate_limited)
                result = self.install(session, directory)
                self.assertEqual(PREVIOUS, result["release"])
                self.assertTrue(result["exe"].is_file())
                self.assertTrue(result["python"].is_file())
                self.assertIn(BASE + PREVIOUS + "/SHA256SUMS.txt", session.calls)
                self.assertIn(BASE + PREVIOUS + "/" + CONTROL, session.calls)
                self.assertIn(BASE + PREVIOUS + "/" + ENGINE, session.calls)
                self.assertNotIn(BASE + LATEST + "/SHA256SUMS.txt", session.calls)
                self.assertNotIn(BASE + LATEST + "/" + NEW_CONTROL, session.calls)
                self.assertNotIn(BASE + LATEST + "/" + NEW_ENGINE, session.calls)

    def test_latest_compatible_release_is_preferred(self):
        session = FakeSession(latest_complete=True)
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(LATEST, self.install(session, directory)["release"])
        self.assertNotIn(BASE + PREVIOUS + "/strata-feed.json", session.calls)

    def test_release_list_when_feed_omits_historical_links(self):
        session = FakeSession(historical_ref=False)
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(PREVIOUS, self.install(session, directory)["release"])
        self.assertIn(strata.RELEASES_API, session.calls)

    def test_no_compatible_release_does_not_replace_existing_marker(self):
        session = FakeSession(rate_limited=True, older_available=False)
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "runtime.json"
            marker.write_text('{"release": "working"}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "未找到"):
                self.install(session, directory)
            self.assertEqual({"release": "working"}, json.loads(marker.read_text()))
        self.assertNotIn(BASE + LATEST + "/" + NEW_CONTROL, session.calls)

    def test_cross_tag_feed_checksum_disagreement_stops_before_download(self):
        session = FakeSession()
        feed = session.routes[BASE + PREVIOUS + "/strata-feed.json"].json.return_value
        feed["shape_engines"]["packages"][0]["sha256"] = "0" * 64
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "SHA-256 不一致"):
                self.install(session, directory)
            self.assertFalse((Path(directory) / "runtime.json").exists())
        self.assertNotIn(BASE + PREVIOUS + "/" + CONTROL, session.calls)
        self.assertNotIn(BASE + PREVIOUS + "/" + ENGINE, session.calls)

    def test_bad_archive_does_not_replace_existing_marker(self):
        session = FakeSession()
        bad = io.BytesIO()
        with zipfile.ZipFile(bad, "w") as archive:
            archive.writestr("strata_control/__init__.py", "")  # no Python executable
        session.add_release(PREVIOUS, [CONTROL, ENGINE], {**session.archives, CONTROL: bad.getvalue()})
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "runtime.json"
            marker.write_text('{"release": "working"}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "压缩包结构不完整"):
                self.install(session, directory)
            self.assertEqual({"release": "working"}, json.loads(marker.read_text()))

    def test_missing_checksum_stops_before_either_archive_download(self):
        session = FakeSession()
        session.routes[BASE + PREVIOUS + "/SHA256SUMS.txt"] = session.response(
            body=(hashlib.sha256(session.archives[CONTROL]).hexdigest() + "  " + CONTROL).encode())
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "runtime.json"
            marker.write_text('{"release": "working"}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "校验信息"):
                self.install(session, directory)
            self.assertEqual({"release": "working"}, json.loads(marker.read_text()))
        self.assertNotIn(BASE + PREVIOUS + "/" + CONTROL, session.calls)
        self.assertNotIn(BASE + PREVIOUS + "/" + ENGINE, session.calls)


if __name__ == "__main__":
    unittest.main()
