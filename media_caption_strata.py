"""Managed Strata Qwen4 vision runtime, kept separate from caption/UI code."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import zipfile
from urllib.parse import urljoin, urlsplit

import requests


RELEASE_API = "https://api.github.com/repos/Niko1221/Strata/releases/latest"
STRATA_CONTEXT_DEFAULT = 8192
STRATA_MODEL_HF = "https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata"
STRATA_MODEL_MS = "https://modelscope.cn/models/strata-engine/Qwen4-35B-A3B-Strata"
STRATA_MODEL_TIERS = (
    ("入门 · Compact", "Compact", "11.49 GB", "官方建议显卡 12 GB；压缩更强，细节需复核"),
    ("均衡 · Balanced", "Balanced", "22.64 GB", "官方建议显卡 24 GB；本机已测同架构 Balanced 视觉"),
    ("旗舰 · Ultra", "Ultra", "28.08 GB", "官方建议显卡 32 GB；精度优先，本机尚未实测"),
)
STRATA_MODEL_PLACEMENT = (
    "下载一档主模型即可，选择不带 -v3 的 .strata 文件；三档是同一 Qwen4-35B-A3B 的不同压缩精度。"
    "以上显存是官方主模型建议，不含视觉、上下文和其他程序开销；显存不足可借助内存/磁盘运行，速度会下降。\n"
    "将主模型、Qwen4-35B-A3B-Vision.strata、Qwen4-35B-A3B-PLE-Q4.gguf 放在同一文件夹。"
    "开启 MTP 才需下载 Qwen4-35B-A3B-MTP.strata。模型无需放进软件目录。\n"
    "完整下载仓库的 tokenizer 文件夹，保留 tokenizer.json、tokenizer_config.json、chat_template.jinja 和 generation_config.json。"
    "本软件加载时会在会话目录自动转换分词器，保留原文件。已有 packs/.../tokenizer 导出目录也可用。\n"
    "在平台设置点击“选择模型”选中主 .strata，再准备内核并加载；自动匹配失败时到“配套设置”手动选择。"
    "不混用其他模型的视觉塔/PLE；本入口暂不支持 GGUF 主模型、-v3 新格式或其他模型家族。"
)


def normalize_strata_options(value) -> dict:
    source = value if isinstance(value, dict) else {}
    result = {key: str(source.get(key) or "").strip() for key in (
        "runtime_dir", "model_path", "vision_path", "ple_path", "mtp_path", "tokenizer_path",
    )}
    try:
        context = int(source.get("context_length") or STRATA_CONTEXT_DEFAULT)
    except (ValueError, TypeError):
        context = STRATA_CONTEXT_DEFAULT
    result["context_length"] = max(4096, min(131072, context))
    effort = source.get("reasoning_effort", "off")
    result["reasoning_effort"] = effort if effort in {"off", "low", "high", "xhigh"} else "off"
    try:
        window = int(source.get("penalty_last_n", 64))
    except (ValueError, TypeError):
        window = 64
    result["penalty_last_n"] = max(1, min(8192, window))
    return result


def runtime_home() -> Path:
    return Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "MediaCaptionTool" / "runtimes" / "strata"


def runtime_layout(directory: str | Path = "") -> dict:
    root = Path(directory) if directory else runtime_home()
    marker = root / "runtime.json"
    if not marker.is_file():
        raise ValueError("尚未准备 Strata 运行库，请点击“准备 / 更新内核”")
    data = json.loads(marker.read_text(encoding="utf-8"))
    for key in ("control", "engine"):
        component = Path(data.get(key) or "")
        if not component.name or component.is_absolute() or len(component.parts) != 1:
            raise ValueError("Strata 运行库清单无效，请重新准备内核")
        data[key] = root / component
        if not data[key].is_dir():
            raise ValueError(f"Strata {key} 目录不完整，请重新准备运行库")
    data["root"] = root
    data["exe"] = data["engine"] / "strata-q4-lite.exe"
    data["python"] = next((p for p in (
        data["control"] / "python" / "python.exe",
        data["control"] / "runtime" / "python.exe",
        data["control"] / "runtime" / "python" / "python.exe",
    ) if p.is_file()), None)
    if not data["exe"].is_file() or data["python"] is None:
        raise ValueError("Strata 运行库文件不完整，请重新准备内核")
    return data


def _download(session, url: str, target: Path, size: int, digest: str, progress, check) -> None:
    if target.is_file() and target.stat().st_size == size:
        with target.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == digest:
                return
    temporary = target.with_suffix(target.suffix + ".part")
    count = 0
    sha = hashlib.sha256()
    last = 0.0
    with session.get(url, stream=True, timeout=(15, 60)) as response:
        response.raise_for_status()
        with temporary.open("wb") as stream:
            for chunk in response.iter_content(1024 * 1024):
                check()
                if not chunk:
                    continue
                stream.write(chunk)
                sha.update(chunk)
                count += len(chunk)
                now = time.monotonic()
                if now - last >= 1:
                    progress(f"下载 {target.name} · {count / 1048576:.0f}/{size / 1048576:.0f} MB")
                    last = now
    if count != size or sha.hexdigest() != digest:
        temporary.unlink(missing_ok=True)
        raise ValueError("Strata 下载文件校验失败，未安装；请重试")
    temporary.replace(target)


def _latest_packages(session):
    response = session.get(RELEASE_API, timeout=(15, 30))
    if response.status_code in (403, 429):
        # Public GitHub API limits are shared by many users behind a proxy.
        # Resolve the official stable release and read its own package feed.
        response = session.get("https://github.com/Niko1221/Strata/releases/latest", timeout=(15, 30))
        response.raise_for_status()
        match = re.fullmatch(r"/Niko1221/Strata/releases/tag/(v[\d.]+)", urlsplit(response.url).path)
        if not match:
            raise ValueError("无法确认 Strata 官方最新版本，请稍后重新准备内核")
        tag = match[1]
        base = f"https://github.com/Niko1221/Strata/releases/download/{tag}/"
        response = session.get(base + "strata-feed.json", timeout=(15, 30))
        response.raise_for_status()
        feed = response.json()
        packages = [*feed.get("control", {}).get("packages", []),
                    *feed.get("shape_engines", {}).get("packages", [])]
        assets = {}
        for package in packages:
            url = urljoin(base, package.get("url", ""))
            if not url.startswith("https://github.com/Niko1221/Strata/releases/download/"):
                continue
            name = urlsplit(url).path.rsplit("/", 1)[-1]
            assets[name] = {"name": name, "browser_download_url": url, "size": package["size"]}
        assets["SHA256SUMS.txt"] = {"browser_download_url": base + "SHA256SUMS.txt"}
    else:
        response.raise_for_status()
        release = response.json()
        tag = str(release["tag_name"])
        assets = {item["name"]: item for item in release["assets"]}
        response = session.get(assets["strata-feed.json"]["browser_download_url"], timeout=(15, 30))
        response.raise_for_status()
        feed = response.json()
    return tag, assets, feed


def install_latest_runtime(directory: str | Path = "", *, progress=lambda _s: None, check=lambda: None) -> dict:
    """Download verified official Windows packages into our own cache only."""
    root = Path(directory) if directory else runtime_home()
    root.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        session.headers["User-Agent"] = "Qianyi-MediaCaptionTool"
        progress("查询 Strata 最新正式版")
        tag, assets, feed = _latest_packages(session)
        controls = [name for name in assets if re.fullmatch(r"strata-control-[\d.]+-windows-x86_64\.zip", name)]
        engines = [name for name in assets if re.fullmatch(r"strata-q4-lite-[\d.]+-windows-x86_64-cuda-cuda13\.tar\.gz", name)]
        if not controls or not engines:
            raise ValueError("最新 Strata 发行版没有适用的 Windows NVIDIA Qwen4 内核")
        version_key = lambda name: tuple(int(v) for v in re.search(r"-(\d+(?:\.\d+)+)-", name)[1].split("."))
        names = {"control": max(controls, key=version_key), "engine": max(engines, key=version_key)}
        checksums_response = session.get(assets["SHA256SUMS.txt"]["browser_download_url"], timeout=(15, 30))
        checksums_response.raise_for_status()
        sums = {line.split()[1].lstrip("*"): line.split()[0] for line in checksums_response.text.splitlines() if len(line.split()) == 2}
        feed_raw = json.dumps(feed)
        destinations = {}
        for kind, name in names.items():
            check()
            if name not in sums or name not in feed_raw:
                raise ValueError(f"官方发布清单缺少 {name}，未安装")
            archive = root / name
            _download(session, assets[name]["browser_download_url"], archive, int(assets[name]["size"]), sums[name], progress, check)
            destination = root / name.removesuffix(".tar.gz").removesuffix(".zip")
            expected = "strata_control" if kind == "control" else "strata-q4-lite.exe"
            complete = (destination / expected).exists()
            if kind == "control":
                complete = complete and (destination / "python" / "python.exe").is_file()
            if not complete:
                progress(f"解压并验证 {kind}")
                stage = Path(tempfile.mkdtemp(prefix=".extract-", dir=root))
                try:
                    if kind == "control":
                        with zipfile.ZipFile(archive) as bundle:
                            for info in bundle.infolist():
                                resolved = (stage / info.filename).resolve()
                                if not resolved.is_relative_to(stage.resolve()):
                                    raise ValueError("Strata 压缩包包含越界路径")
                            bundle.extractall(stage)
                    else:
                        with tarfile.open(archive) as bundle:
                            bundle.extractall(stage, filter="data")
                    # Official archives may carry a single containing folder.
                    candidates = [stage, *[p for p in stage.iterdir() if p.is_dir()]]
                    source = next((p for p in candidates if (p / expected).exists()), None)
                    if source is None:
                        raise ValueError(f"Strata {kind} 压缩包结构不完整")
                    if destination.exists():
                        backup = root / (destination.name + ".incomplete-" + stage.name)
                        destination.replace(backup)
                    source.replace(destination)
                finally:
                    if stage.exists():
                        shutil.rmtree(stage)
            destinations[kind] = destination.name
        marker = {"release": tag, **destinations}
        temporary = root / "runtime.json.tmp"
        temporary.write_text(json.dumps(marker, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(root / "runtime.json")
    progress(f"Strata {tag} 运行库已就绪")
    return runtime_layout(root)


def discover_qwen4_files(model: str | Path) -> dict[str, str]:
    path = Path(model)
    if path.is_dir():
        matches = [p for p in path.glob("*.strata") if not any(word in p.stem.casefold() for word in ("vision", "mtp"))]
        if len(matches) != 1:
            raise ValueError("请选择一个 Qwen4 主模型 .strata 文件")
        path = matches[0]
    root = path.parent
    result = {"model_path": str(path)}
    for key, name in (
        ("vision_path", "Qwen4-35B-A3B-Vision.strata"),
        ("ple_path", "Qwen4-35B-A3B-PLE-Q4.gguf"),
        ("mtp_path", "Qwen4-35B-A3B-MTP.strata"),
    ):
        candidate = root / name
        result[key] = str(candidate) if candidate.is_file() else ""
    if not result["ple_path"] and (root / "Qwen4-35B-A3B-PLE-Q8_0.gguf").is_file():
        result["ple_path"] = str(root / "Qwen4-35B-A3B-PLE-Q8_0.gguf")
    tokenizers = [*root.glob("packs/*/tokenizer"), root / "tokenizer", root / "sc117_tokenizer"]
    result["tokenizer_path"] = str(next((p for p in tokenizers if (p / "vocab.json").is_file()),
                                       next((p for p in tokenizers if (p / "tokenizer.json").is_file()), "")))
    return result


def validate_qwen4_files(options: dict) -> None:
    for key, label in (("model_path", "主模型"), ("vision_path", "视觉塔"), ("ple_path", "PLE 表")):
        path = Path(options.get(key) or "")
        if not path.is_file():
            raise ValueError(f"Strata {label}不存在，请重新选择")
        with path.open("rb") as stream:
            magic = stream.read(8)
        if key == "ple_path":
            if not magic.startswith(b"GGUF"):
                raise ValueError("Strata PLE 表不是有效的 GGUF 文件")
        elif magic != b"STRATA\x00\x01":
            raise ValueError(f"Strata {label}文件头无效")
    if any(word in Path(options["model_path"]).stem.casefold() for word in ("vision", "mtp")):
        raise ValueError("视觉塔或 MTP 文件不能作为主模型")
    if "-v3" in Path(options["model_path"]).stem.casefold():
        raise ValueError("当前接入已验证原生 .strata 格式；-v3 尚未适配，请下载不带 -v3 的 Compact / Balanced / Ultra")
    tokenizer = Path(options.get("tokenizer_path") or "")
    if (tokenizer / "vocab.json").is_file():
        required = ("vocab.json", "merges.txt", "token_type.json", "tokenizer.json", "chat_template.jinja")
    else:
        required = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json")
    missing = [name for name in required if not (tokenizer / name).is_file()]
    if missing:
        raise ValueError("分词器不完整，缺少 " + "、".join(missing) + "；请下载配套 tokenizer 整个文件夹或选择完整导出目录")


def engine_features(layout: dict) -> dict:
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    result = subprocess.run([str(layout["exe"]), "--features"], cwd=layout["engine"], capture_output=True, text=True, errors="replace", timeout=20, creationflags=flags)
    if result.returncode:
        raise RuntimeError("Strata 内核无法启动：" + (result.stderr or result.stdout)[-800:])
    for line in result.stdout.splitlines():
        if line.startswith("features "):
            features = dict(word.split("=", 1) for word in line.split()[1:] if "=" in word)
            if features.get("vision") != "1" or features.get("serve") != "1":
                raise RuntimeError("当前 Strata 内核不支持视觉服务，禁止降级为纯文字反推")
            return features
    raise RuntimeError("Strata 未报告视觉能力，无法确认图片可被识别")


def build_vision_config(options: dict, layout: dict) -> dict:
    validate_qwen4_files(options)
    args = [
        "--model", options["model_path"], "--ple-gguf", options["ple_path"],
        "--max-ctx", str(int(options.get("context_length", STRATA_CONTEXT_DEFAULT))),
        "--kv", "int8", "--vision", options["vision_path"],
        "--vision-max-pixels", "1048576",
    ]
    mtp = bool(options.get("enable_mtp"))
    if mtp and not Path(options.get("mtp_path") or "").is_file():
        raise ValueError("已启用 MTP，但未找到 MTP.strata 配套文件")
    stem = Path(options["model_path"]).stem.casefold()
    tier = next((name for name in ("compact", "balanced", "ultra") if name in stem), "custom")
    return {
        "exe": str(layout["exe"]), "cwd": str(layout["engine"]),
        "arch": "qwen4exp_q4_lite", "backend": "cuda",
        "model_name": "qwen4-35b-a3b-" + tier, "args": args,
        "tokenizer": options["tokenizer_path"], "lib_dirs": [str(layout["engine"])],
        "qwen4_mtp": options.get("mtp_path") if mtp else None,
        "qwen4_mtp_mode": "on" if mtp else "off", "mtp": mtp,
        "effort": "off", "open_browser": False, "parallel": 1,
        "idle_unload_seconds": 0, "fit_max_tokens": False,
    }


class StrataRuntime:
    """Own exactly one local server tree; never stop another Strata instance."""

    def __init__(self):
        self.process = None
        self.endpoint = ""
        self.model_id = ""
        self.log_path: Path | None = None
        self.features: dict = {}
        self._log = None
        self._fingerprint = ""
        self._start_lock = threading.RLock()
        self.request_lock = threading.RLock()

    @property
    def loaded(self) -> bool:
        return self.process is not None and self.process.poll() is None and bool(self.endpoint)

    def log_tail(self) -> str:
        if self.log_path is None:
            return ""
        try:
            with self.log_path.open("rb") as stream:
                stream.seek(max(0, self.log_path.stat().st_size - 3500))
                return stream.read().decode("utf-8", errors="replace")
        except OSError:
            return ""

    def start(self, options: dict, token, progress=lambda _s: None) -> str:
        with self._start_lock:
            options = {**normalize_strata_options(options), "enable_mtp": bool(options.get("enable_mtp", False))}
            for key in ("runtime_dir", "model_path", "vision_path", "ple_path", "mtp_path", "tokenizer_path"):
                if options[key]:
                    options[key] = str(Path(options[key]).expanduser().resolve())
            fingerprint = json.dumps({key: value for key, value in options.items()
                                      if key not in {"reasoning_effort", "penalty_last_n"}}, sort_keys=True)
            if self.loaded and self._fingerprint == fingerprint:
                return self.endpoint
            self.close()
            token.check()
            layout = runtime_layout(options.get("runtime_dir", ""))
            self.features = engine_features(layout)
            config = build_vision_config(options, layout)
            if layout["python"] is None:
                raise ValueError("Strata 内置 Python 不完整，请重新准备内核")
            session_root = layout["root"] / "sessions"
            session_root.mkdir(exist_ok=True)
            session = Path(tempfile.mkdtemp(prefix="vision-", dir=session_root))
            config_path, ready = session / "config.json", session / "ready.json"
            config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
            self.log_path = session / "server.log"
            self._log = self.log_path.open("w", encoding="utf-8")
            # Use the official bundled interpreter and server directly.  Do
            # not invoke its global updater or alter the user's Strata profile.
            host = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent)) / "strata_host.py"
            command = [str(layout["python"]), "-I", "-u", str(host), str(layout["control"]),
                       "--engine", "strata", "--config", str(config_path),
                       "--tokenizer", options["tokenizer_path"], "--host", "127.0.0.1",
                       "--port", "0", "--ready-file", str(ready), "--offline"]
            env = dict(os.environ)
            for key in ("PYTHONHOME", "PYTHONPATH", "TCL_LIBRARY", "TK_LIBRARY", "STRATA_API_KEY", "STRATA_TELEMETRY_KEY"):
                env.pop(key, None)
            env["PYTHONUTF8"] = "1"
            env["PATH"] = str(layout["engine"]) + os.pathsep + env.get("PATH", "")
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            try:
                progress("正在加载 Strata Qwen4 主模型与视觉塔，首次加载需要等待")
                self.process = subprocess.Popen(command, cwd=layout["control"], env=env,
                                                stdin=subprocess.DEVNULL, stdout=self._log,
                                                stderr=subprocess.STDOUT, creationflags=flags)
                deadline, last = time.monotonic() + 600, 0.0
                with requests.Session() as http:
                    http.trust_env = False
                    while time.monotonic() < deadline:
                        token.check()
                        if self.process is None or self.process.poll() is not None:
                            raise RuntimeError("Strata 加载失败：\n" + self.log_tail())
                        if ready.is_file():
                            data = json.loads(ready.read_text(encoding="utf-8"))
                            endpoint = str(data["api_url"]).rstrip("/") + "/v1"
                            response = http.get(endpoint + "/models", timeout=(2, 5))
                            response.raise_for_status()
                            inventory = response.json().get("data") or []
                            item = next((m for m in inventory if m.get("id") == data["model_id"]), {})
                            modalities = (item.get("architecture") or {}).get("input_modalities") or []
                            if "image" not in modalities:
                                raise RuntimeError("Strata 实际服务没有启用图片输入，已停止；禁止以纯文字模式打标。\n" + self.log_tail())
                            self.endpoint, self.model_id = endpoint, data["model_id"]
                            self._fingerprint = fingerprint
                            progress("Strata 视觉模型已加载，图片输入已确认")
                            return endpoint
                        now = time.monotonic()
                        if now - last >= 15:
                            progress("Strata 正在加载：" + self.log_tail().strip().split("\n")[-1][:180])
                            last = now
                        token.wait(0.25)
                raise RuntimeError("Strata 加载超时：\n" + self.log_tail())
            except BaseException:
                self.close()
                raise

    def close(self) -> None:
        with self._start_lock:
            self._close_owned_process()

    def _close_owned_process(self) -> None:
        process = self.process
        self.process = None
        self.endpoint = self.model_id = self._fingerprint = ""
        if process is not None and process.poll() is None:
            if os.name == "nt":
                try:
                    subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                                   capture_output=True, timeout=20,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                except (OSError, subprocess.TimeoutExpired):
                    if process.poll() is None:
                        process.kill()
            else:
                process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
        if self._log is not None:
            self._log.close()
            self._log = None
