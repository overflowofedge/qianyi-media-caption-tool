"""Strata integration boundaries; no real models, private media or network."""
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

from PIL import Image
import media_caption_core as core
import media_caption_strata as strata
import strata_host
from media_caption_sampling import validate_sampling_input, STRATA_PRESETS


def model_files(root):
    for name, magic in (
        ("Qwen4-35B-A3B-Balanced.strata", b"STRATA\x00\x01"),
        ("Qwen4-35B-A3B-Vision.strata", b"STRATA\x00\x01"),
        ("Qwen4-35B-A3B-PLE-Q4.gguf", b"GGUF"),
        ("Qwen4-35B-A3B-MTP.strata", b"STRATA\x00\x01"),
    ):
        (root / name).write_bytes(magic)
    tokenizer = root / "packs" / "exported" / "tokenizer"
    tokenizer.mkdir(parents=True)
    (tokenizer / "vocab.json").write_text("{}")
    for name in ("merges.txt", "token_type.json", "tokenizer.json", "chat_template.jinja"):
        (tokenizer / name).write_text("{}")
    (root / "sc117_tokenizer").mkdir()
    (root / "sc117_tokenizer" / "tokenizer.json").write_text("{}")
    return strata.discover_qwen4_files(root)


class RuntimeStub:
    def __init__(self):
        self.request_lock = threading.RLock()
        self.model_id = "qwen4-visual"
        self.start = mock.Mock(return_value="http://127.0.0.1:9001/v1")
        self.close = mock.Mock()


class StrataTests(unittest.TestCase):
    def test_sampler_rejects_invalid_numbers_without_clamping_and_validates_both_routes(self):
        for values in STRATA_PRESETS.values():
            validate_sampling_input(values, strata=True)
        for key, value in (("top_k", 65), ("seed", 0), ("temperature", "NaN"),
                           ("max_tokens", "512.5"), ("max_tokens", "1e3"), ("top_p", 0)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_sampling_input({**STRATA_PRESETS["稳定标注"], key: value}, strata=True)
        validate_sampling_input({"max_tokens": 1600, "temperature": "not-supported"}, keys={"max_tokens"})
        validate_sampling_input({**STRATA_PRESETS["稳定标注"], "top_k": 0, "seed": 0}, strata=False)

    def test_raw_tokenizer_is_converted_only_inside_owned_session(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            options = model_files(root)
            raw = root / "raw-tokenizer"
            raw.mkdir()
            for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
                (raw / name).write_text("{}")
            strata.validate_qwen4_files({**options, "tokenizer_path": str(raw)})
            config = root / "config.json"
            config.write_text(json.dumps({"tokenizer": str(raw)}))
            convert = mock.Mock()
            with mock.patch.dict("sys.modules", {"strata_tokenizer": SimpleNamespace(extract_hf=convert)}), \
                 mock.patch("sys.path", list(__import__("sys").path)):
                strata_host.prepare_tokenizer(config, root)
            convert.assert_called_once_with(raw, root / "converted", pre="qwen35")
            self.assertEqual(str(root / "converted" / "tokenizer"), json.loads(config.read_text())["tokenizer"])
            self.assertFalse((raw / "vocab.json").exists())

    def test_strata_thinking_strength_and_window_are_sent_independently_of_cleanup(self):
        runtime = RuntimeStub()
        for cleanup in (True, False):
            client = core.StrataCaptionClient({"reasoning_effort": "high", "penalty_last_n": 256},
                        core.CancellationToken(), sampling=STRATA_PRESETS["稳定标注"],
                        runtime=runtime, remove_thinking_tags=cleanup)
            self.assertEqual("high", client._sampling_payload()["reasoning_effort"])
            self.assertEqual(256, client._sampling_payload()["penalty_last_n"])

    def test_installer_can_read_official_feed_when_github_api_is_rate_limited(self):
        control = "strata-control-0.1.78-windows-x86_64.zip"
        engine = "strata-q4-lite-0.1.77-windows-x86_64-cuda-cuda13.tar.gz"
        feed = {"control": {"packages": [{"url": control, "size": 100}]},
                "shape_engines": {"packages": [{"url": engine, "size": 200}]}}
        session = mock.Mock()
        session.get.side_effect = [
            SimpleNamespace(status_code=403),
            mock.Mock(url="https://github.com/Niko1221/Strata/releases/tag/v0.2.29"),
            mock.Mock(json=lambda: feed),
        ]
        tag, assets, _ = strata._latest_packages(session)
        self.assertEqual("v0.2.29", tag)
        self.assertTrue(assets[engine]["browser_download_url"].endswith("v0.2.29/" + engine))
        self.assertEqual(100, assets[control]["size"])

    def test_companions_and_exported_tokenizer_are_required(self):
        with tempfile.TemporaryDirectory() as directory:
            options = model_files(Path(directory))
            strata.validate_qwen4_files(options)
            self.assertIn("packs", options["tokenizer_path"])
            for key in ("vision_path", "ple_path", "tokenizer_path"):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    strata.validate_qwen4_files({**options, key: ""})
            with self.assertRaisesRegex(ValueError, "主模型"):
                strata.validate_qwen4_files({**options, "model_path": options["vision_path"]})

    def test_visual_config_always_attaches_vision_and_checks_optional_mtp(self):
        with tempfile.TemporaryDirectory() as directory:
            options = {**model_files(Path(directory)), "context_length": 8192}
            layout = {"exe": Path("engine.exe"), "engine": Path("engine")}
            cfg = strata.build_vision_config(options, layout)
            self.assertIn(options["vision_path"], cfg["args"])
            self.assertIn(options["ple_path"], cfg["args"])
            self.assertFalse(cfg["mtp"])
            with self.assertRaisesRegex(ValueError, "MTP"):
                strata.build_vision_config({**options, "enable_mtp": True, "mtp_path": ""}, layout)
            cfg = strata.build_vision_config({**options, "enable_mtp": True}, layout)
            self.assertEqual(options["mtp_path"], cfg["qwen4_mtp"])
            for tier in ("Compact", "Ultra"):
                main = Path(directory) / f"Qwen4-35B-A3B-{tier}.strata"
                main.write_bytes(b"STRATA\x00\x01")
                cfg = strata.build_vision_config({**options, "model_path": str(main)}, layout)
                self.assertEqual("qwen4-35b-a3b-" + tier.lower(), cfg["model_name"])
                self.assertIn(str(main), cfg["args"])

    def test_sampling_snapshot_and_image_are_sent_with_correct_native_names(self):
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "scene.png"
            Image.new("RGB", (24, 24), "blue").save(image)
            requests = []
            def sender(method, url, **kwargs):
                requests.append((url, kwargs["json"]))
                return SimpleNamespace(status_code=200, headers={}, json=lambda: {
                    "choices": [{"message": {"content": "<think>hidden</think>A blue square."}, "finish_reason": "stop"}]
                })
            sampling = {"max_tokens": 777, "temperature": 0.35, "top_p": 0.81, "top_k": 27,
                        "min_p": 0.06, "repeat_penalty": 1.13, "presence_penalty": 0.15,
                        "frequency_penalty": 0.25, "seed": 42}
            runtime = RuntimeStub()
            client = core.StrataCaptionClient({}, core.CancellationToken(), core.HttpTransport(sender),
                                              sampling=sampling, runtime=runtime)
            self.assertEqual("A blue square.", client.caption_image(image, "Describe this image"))
            url, payload = requests[0]
            self.assertEqual("http://127.0.0.1:9001/v1/chat/completions", url)
            for key, value in sampling.items():
                self.assertEqual(value, payload["repetition_penalty" if key == "repeat_penalty" else key])
            self.assertNotIn("repeat_penalty", payload)
            self.assertEqual("off", payload["reasoning_effort"])
            self.assertTrue(payload["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/"))
            client.remove_thinking_tags = False
            self.assertEqual("off", client._sampling_payload()["reasoning_effort"])
            client.reasoning_effort = "high"
            self.assertEqual("high", client._sampling_payload()["reasoning_effort"])
            client.close()
            runtime.close.assert_not_called()  # app owns the loaded instance

    def test_unsupported_sampling_fails_before_model_load(self):
        runtime = RuntimeStub()
        for sampling in ({"top_k": 0}, {"top_k": 65}, {"top_k": 40, "seed": 0}):
            with self.subTest(sampling=sampling), self.assertRaises(ValueError):
                core.StrataCaptionClient({}, core.CancellationToken(), sampling=sampling, runtime=runtime)
        runtime.start.assert_not_called()

    def test_batch_refusal_or_truncation_never_overwrites_txt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "scene.png"
            Image.new("RGB", (24, 24)).save(image)
            responses = (
                {"content": "A blue square."},
                {"refusal": "Content policy restriction", "content": None},
                {"content": "A truncated caption", "finish_reason": "length"},
            )
            runtime = RuntimeStub()
            for index, response in enumerate(responses):
                choice = {"message": response, "finish_reason": response.get("finish_reason", "stop")}
                def sender(method, url, **kwargs):
                    return SimpleNamespace(status_code=200, headers={}, json=lambda: {"choices": [choice]})
                events = []
                with mock.patch.object(core, "app_data_dir", return_value=root / "appdata"):
                    summary = core.BatchRunner(lambda k, p: events.append((k, p)), core.HttpTransport(sender)).run(
                        root, "image", "Describe image", core.DEFAULT_MODEL_KEY, "", backend="local",
                        local_runtime="strata", strata_options={"model_path": "model.strata"},
                        strata_runtime=runtime, sampling={"top_k": 40}, skip_existing=False,
                    )
                txt = core.caption_path_for(image)
                self.assertEqual("A blue square.", txt.read_text(encoding="utf-8"))
                self.assertEqual(1 if index == 0 else 0, summary.success)
                self.assertEqual(0 if index == 0 else 1, summary.failed)
                state_file = next((root / "appdata" / "projects").glob("*/state.json"))
                state = json.loads(state_file.read_text(encoding="utf-8"))
                self.assertEqual("strata", state["metadata"]["provider"])
                if index:
                    self.assertTrue(summary.failures[0][1])
            runtime.close.assert_not_called()

    def test_native_capability_check_refuses_nonvisual_engine(self):
        layout = {"exe": "engine.exe", "engine": "."}
        with mock.patch.object(strata.subprocess, "run", return_value=SimpleNamespace(
            returncode=0, stdout="features vision=0 serve=1", stderr="")):
            with self.assertRaisesRegex(RuntimeError, "视觉"):
                strata.engine_features(layout)

    def test_equivalent_load_options_reuse_the_same_process(self):
        runtime = strata.StrataRuntime()
        runtime.process = mock.Mock()
        runtime.process.poll.return_value = None
        runtime.endpoint = "http://127.0.0.1:9001/v1"
        options = {"model_path": str(Path("test.strata").resolve()), "context_length": 8192}
        runtime._fingerprint = json.dumps({key: value for key, value in {**strata.normalize_strata_options(options), "enable_mtp": False}.items()
                                          if key not in {"reasoning_effort", "penalty_last_n"}}, sort_keys=True)
        with mock.patch.object(runtime, "close") as close:
            self.assertEqual(runtime.endpoint, runtime.start(options, core.CancellationToken()))
            self.assertEqual(runtime.endpoint, runtime.start({**options, "enable_mtp": False}, core.CancellationToken()))
            self.assertEqual(runtime.endpoint, runtime.start({**options, "reasoning_effort": "high", "penalty_last_n": 256}, core.CancellationToken()))
        close.assert_not_called()

    def test_text_only_advertisement_stops_owned_server_and_cancel_cleans_up(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            process = mock.Mock(pid=12345)
            process.poll.return_value = None
            layout = {"root": root, "control": root, "engine": root, "python": root / "python.exe"}
            def spawn(*args, **kwargs):
                ready = next((root / "sessions").glob("*/ready.json"), None)
                if ready is None:
                    session = next((root / "sessions").iterdir())
                    ready = session / "ready.json"
                ready.write_text(json.dumps({"api_url": "http://127.0.0.1:9001", "model_id": "qwen4"}))
                return process
            response = mock.Mock()
            response.json.return_value = {"data": [{"id": "qwen4", "architecture": {"input_modalities": ["text"]}}]}
            session = mock.MagicMock()
            session.__enter__.return_value.get.return_value = response
            runtime = strata.StrataRuntime()
            with (mock.patch.object(strata, "runtime_layout", return_value=layout),
                  mock.patch.object(strata, "engine_features", return_value={"vision": "1"}),
                  mock.patch.object(strata, "build_vision_config", return_value={}),
                  mock.patch.object(strata.subprocess, "Popen", side_effect=spawn),
                  mock.patch.object(strata.subprocess, "run") as kill,
                  mock.patch.object(strata.requests, "Session", return_value=session)):
                with self.assertRaisesRegex(RuntimeError, "纯文字"):
                    runtime.start({"tokenizer_path": "tokenizer"}, core.CancellationToken())
                self.assertFalse(runtime.loaded)
                self.assertIsNone(runtime._log)
                self.assertIn("12345", kill.call_args.args[0])
                token = core.CancellationToken()
                token.cancel()
                with self.assertRaises(core.CancelledError):
                    runtime.start({}, token)

    def test_host_adapter_uses_actual_loaded_engine_flag_only(self):
        class Service:
            def has_vision(self):
                return "original"
        server = SimpleNamespace(Service=Service)
        seen = []
        def main():
            for q4s, images in ((True, 1), (True, 0), (True, None), (False, 0)):
                service = server.Service()
                service.q4s = q4s
                service.engine = SimpleNamespace(info={"images": images})
                seen.append(service.has_vision())
        server.main = main
        with mock.patch.dict("sys.modules", {"serve": SimpleNamespace(server=server)}), \
             mock.patch("sys.argv", ["strata_host.py", "control"]), \
             mock.patch("sys.path", list(__import__("sys").path)):
            strata_host.main()
        self.assertEqual([True, False, False, "original"], seen)

    def test_settings_roundtrip_and_diagnostics_never_fall_back_to_hf(self):
        class Secrets(core.SecretStore):
            def get(self): return ""
            def set(self, value): pass
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            options = model_files(root)
            store = core.SettingsStore(root / "settings.json", root / "legacy.json", Secrets())
            settings = store.load()
            settings.update(backend="local", local_runtime="strata", strata_options=options)
            store.save(settings)
            self.assertEqual("strata", store.load()["local_runtime"])
            self.assertEqual(options["vision_path"], store.load()["strata_options"]["vision_path"])
            with mock.patch.object(core, "runtime_layout", side_effect=ValueError("尚未准备运行库")):
                report = core.diagnose_runtime_configuration(backend="local", local_runtime="strata", strata_options=options)
            self.assertFalse(report["ok"])  # no runtime in isolated appdata
            self.assertTrue(any(c["key"] == "strata_model" and c["ok"] for c in report["checks"]))
            self.assertFalse(any(c["key"].startswith("hf_") for c in report["checks"]))


if __name__ == "__main__":
    unittest.main()
