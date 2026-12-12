"""Real local Qwen4 image smoke test; never uses the user's private media."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageDraw
import media_caption_core as core
from media_caption_core import CancellationToken, StrataCaptionClient
from media_caption_strata import StrataRuntime, discover_qwen4_files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tokenizer-dir", help="Optional raw official tokenizer folder; tests automatic local conversion")
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    scenes = (
        ("red-circle-blue-square", "red", "blue"),
        ("green-circle-yellow-square", "green", "yellow"),
    )
    runtime = StrataRuntime()
    report = {"success": False, "results": []}
    options = {**discover_qwen4_files(args.model_dir), "context_length": 8192}
    if args.tokenizer_dir:
        options["tokenizer_path"] = args.tokenizer_dir
    try:
        start = time.monotonic()
        client = StrataCaptionClient(
            options,
            CancellationToken(), runtime=runtime,
            sampling={"top_k": 40, "temperature": 0.1, "max_tokens": 512, "seed": 42},
            progress=lambda text: print(text, flush=True),
        )
        report["load_seconds"] = round(time.monotonic() - start, 2)
        report["engine_features"] = runtime.features
        for name, circle_color, square_color in scenes:
            image = Image.new("RGB", (768, 512), "white")
            draw = ImageDraw.Draw(image)
            draw.ellipse((70, 140, 270, 340), fill=circle_color)
            draw.rectangle((450, 140, 650, 340), fill=square_color)
            path = output / (name + ".png")
            image.save(path)
            image.close()
            start = time.monotonic()
            answer = client.caption_image(path, "Describe the visible geometric shapes, their colors and left/right positions in English. Only report what is visible. Do not reason aloud.")
            lower = answer.casefold()
            correct = all(word in lower for word in (circle_color, square_color, "circle", "square"))
            report["results"].append({"image": path.name, "answer": answer, "seconds": round(time.monotonic() - start, 2), "expected_colors_and_shapes": correct})
            print(json.dumps(report["results"][-1], ensure_ascii=False), flush=True)
        report["success"] = all(item["expected_colors_and_shapes"] for item in report["results"])
        batch_pid = runtime.process.pid
        events = []
        with mock.patch.object(core, "app_data_dir", return_value=output / "batch-journal"):
            summary = core.BatchRunner(lambda kind, payload: events.append((kind, payload))).run(
                output, "image", "Describe the visible geometric shapes, colors and positions in English.",
                core.DEFAULT_MODEL_KEY, "", backend="local", local_runtime="strata",
                strata_options=options,
                strata_runtime=runtime, sampling={"top_k": 40, "temperature": 0.1, "max_tokens": 512, "seed": 42},
                concurrency=2, skip_existing=False, output_language="en",
            )
        outputs = []
        for name, circle_color, square_color in scenes:
            txt = output / (name + ".txt")
            caption = txt.read_text(encoding="utf-8") if txt.is_file() else ""
            outputs.append({"file": txt.name, "caption": caption,
                            "correct": all(word in caption.casefold() for word in (circle_color, square_color, "circle", "square"))})
        report["batch"] = {"success": summary.success, "failed": summary.failed,
                           "seconds": round(summary.elapsed_seconds, 2), "outputs": outputs,
                           "reused_loaded_runtime": runtime.loaded and runtime.process.pid == batch_pid}
        report["success"] = report["success"] and report["batch"]["reused_loaded_runtime"]
        report["success"] = report["success"] and summary.success == 2 and all(item["correct"] for item in outputs)
        print(json.dumps(report["batch"], ensure_ascii=False), flush=True)
    except Exception as error:
        report["error"] = str(error)
        print(str(error), flush=True)
    finally:
        report["server_log"] = str(runtime.log_path or "")
        runtime.close()
        (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
