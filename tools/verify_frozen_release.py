"""Verify public one-file packaging and isolated startup without user settings."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from PyInstaller.archive.readers import CArchiveReader
from media_caption_core import APP_VERSION


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("exe", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    original = args.exe.resolve()
    archive = CArchiveReader(str(original))
    assert archive.extract("strata_host.py") == (ROOT / "strata_host.py").read_bytes()
    modules = archive.open_embedded_archive("PYZ.pyz").toc
    for name in ("media_caption_core", "media_caption_worker", "media_caption_sampling", "media_caption_strata"):
        assert name in modules, name
    for name in archive.toc:
        assert Path(name).name.casefold() not in {"settings.json", "credentials.bin", "config.json"}, name
        assert not name.casefold().endswith((".strata", ".gguf", ".safetensors")), name
    results = []
    with tempfile.TemporaryDirectory(prefix="qianyi-exe-check-") as directory:
        folder = Path(directory)
        executable = folder / original.name
        shutil.copy2(original, executable)
        environment = os.environ.copy()
        for name in ("PYTHONHOME", "PYTHONPATH", "TCL_LIBRARY", "TK_LIBRARY"):
            environment.pop(name, None)
        environment["LOCALAPPDATA"] = str(folder / "local")
        environment["APPDATA"] = str(folder / "roaming")
        environment["PATH"] = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")
        for profile in ("first_start", "repeat_start", "strata_saved_settings"):
            if profile == "strata_saved_settings":
                settings = folder / "local" / "MediaCaptionTool" / "settings.json"
                settings.parent.mkdir(parents=True, exist_ok=True)
                settings.write_text(json.dumps({"backend": "local", "local_runtime": "strata", "auto_check_updates": False}), encoding="utf-8")
            completed = subprocess.run([str(executable), "--smoke-test"], cwd=folder, env=environment, capture_output=True, timeout=90, creationflags=0x08000000)
            assert completed.returncode == 0, (profile, completed.returncode, completed.stderr.decode(errors="replace"))
            results.append({"profile": profile, "exit_code": completed.returncode})
    report = {"version": APP_VERSION, "success": True, "sha256": hashlib.sha256(original.read_bytes()).hexdigest(), "startup": results, "archive_verified": True}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
