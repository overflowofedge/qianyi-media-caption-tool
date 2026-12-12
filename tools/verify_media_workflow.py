"""Exercise real FFmpeg operations through the source or frozen media worker."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib import error, request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import imageio_ffmpeg
from media_caption_worker import MediaWorkerController, MediaWorkerError


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checks = []
    with tempfile.TemporaryDirectory(prefix="qianyi-media-check-") as directory:
        folder = Path(directory)
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        video, audio = folder / "synthetic.mp4", folder / "synthetic.wav"
        for destination, inputs, codecs in (
            (video, ["-f", "lavfi", "-i", "testsrc2=size=320x240:rate=12", "-f", "lavfi", "-i", "sine=frequency=440"], ["-c:v", "libx264", "-c:a", "aac"]),
            (audio, ["-f", "lavfi", "-i", "sine=frequency=660"], ["-c:a", "pcm_s16le"]),
        ):
            subprocess.run([ffmpeg, "-y", "-hide_banner", "-loglevel", "error", *inputs, "-t", "3", *codecs, str(destination)], check=True, timeout=30, creationflags=0x08000000)
        controller = MediaWorkerController([folder], startup_timeout=30)
        if args.exe:
            controller._command = lambda: [str(args.exe.resolve()), "--qianyi-worker", "--port", str(controller.port)]
        process = None
        try:
            assert controller.health()["protocol"] == 1
            process = controller.process
            checks.append("worker_health")
            probe = controller.probe(video)
            assert probe["video_streams"] and probe["audio_streams"]
            assert abs(probe["duration"] - 3) < 0.3
            checks.append("probe_video_audio_duration")
            for strategy in ("uniform", "smart"):
                frames = controller.extract_frames(video, folder / strategy, frame_count=4, max_width=320, strategy=strategy)
                assert frames and all(path.is_file() and path.stat().st_size for path in frames)
                checks.append("frames_" + strategy)
            for include_audio in (True, False):
                clip = controller.trim_video(video, folder / f"clip-{include_audio}.mp4", 0.5, 2.0, include_audio)
                info = controller.probe(clip)
                assert info["video_streams"] and bool(info["audio_streams"]) == include_audio
                assert abs(info["duration"] - 1.5) < 0.3
                checks.append("trim_with_audio" if include_audio else "trim_muted")
            wrapped = controller.trim_video(audio, folder / "wrapped.mp4", 0.5, 2.0)
            info = controller.probe(wrapped)
            assert info["video_streams"] and info["audio_streams"]
            checks.append("audio_wrapped_video")
            extracted = controller.extract_audio(video, folder / "extracted.wav")
            assert controller.probe(extracted)["audio_streams"]
            checks.append("extract_audio")
            opener = request.build_opener(request.ProxyHandler({}))
            unauthorized = request.Request(f"http://127.0.0.1:{controller.port}/health", headers={"Authorization": "Bearer invalid"})
            try:
                opener.open(unauthorized, timeout=3)
            except error.HTTPError as response:
                assert response.code == 401
            else:
                raise AssertionError("Worker accepted invalid credentials")
            checks.append("authentication_rejection")
            with tempfile.TemporaryDirectory(prefix="qianyi-outside-check-") as outside:
                foreign = Path(outside) / "outside.mp4"
                foreign.write_bytes(video.read_bytes())
                try:
                    controller.probe(foreign)
                except MediaWorkerError:
                    pass
                else:
                    raise AssertionError("Worker read outside allowed roots")
            checks.append("allowed_root_enforcement")
        finally:
            controller.close()
        assert process is not None and process.poll() is not None
        checks.append("shutdown_no_orphan")
    report = {"success": True, "mode": "frozen" if args.exe else "source", "checks": checks}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
