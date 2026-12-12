"""Thin host for the official bundled Strata server (not the GUI process)."""
import sys
import json
from pathlib import Path


def prepare_tokenizer(config_path: Path, control: Path):
    """Use Strata's own HF converter; only write into our owned session."""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    source = Path(config["tokenizer"])
    if (source / "vocab.json").is_file():
        return
    sys.path.insert(0, str(control / "tools"))
    from strata_tokenizer import extract_hf
    destination = config_path.parent / "converted"
    extract_hf(source, destination, pre="qwen35")
    config["tokenizer"] = str(destination / "tokenizer")
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    control = sys.argv.pop(1)
    sys.path.insert(0, control)
    if "--config" in sys.argv:
        prepare_tokenizer(Path(sys.argv[sys.argv.index("--config") + 1]), Path(control))
    from serve import server

    class VisionVerifiedService(server.Service):
        def has_vision(self):
            # Control 0.1.78 routes Qwen4 images in Service.prepare, but omits
            # q4s from has_vision. Use the *loaded* engine's INFO images=1,
            # exactly as its image admission path does, never a filename guess.
            if getattr(self, "q4s", False):
                return str((getattr(self.engine, "info", None) or {}).get("images")) == "1"
            return super().has_vision()

    server.Service = VisionVerifiedService
    return server.main()


if __name__ == "__main__":
    raise SystemExit(main())
