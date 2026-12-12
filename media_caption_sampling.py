"""Shared sampler vocabulary, input validation and Qwen4 starting profiles."""
from __future__ import annotations

import math


# Keep UI bounds and request validation together. These are workbench bounds;
# each API provider still advertises its own accepted subset.
SAMPLING_FIELDS = {
    "max_tokens": ("输出上限", "Max Tokens", 64, 32768, 64, int,
        "最多生成的 token 数，不是汉字数，也不等于上下文长度。上限不会强制生成到该长度。"
        "\n视觉标注可从 1024–2048 开始，长描述或思考需增加；输入图片、提示词和输出共用上下文。截断时应重试，不能当完整标注。"),
    "temperature": ("随机性", "Temperature", 0.0, 2.0, 0.05, float,
        "缩放下一 token 的概率分布。0 为贪心解码，Top P / Top K / Min P 此时不控制选词。"
        "\n客观打标可从 0.1–0.35 试起；低温不保证事实准确。Qwen4 官方关思考基线 0.7、开思考 1.0。一次只调整一个参数并用同一组图片对比。"),
    "top_p": ("累计概率", "Top P", 0.01, 1.0, 0.01, float,
        "保留累计概率达到 P 的候选；1 表示不做该过滤，范围 0.01–1。"
        "\n打标起点 0.9；Qwen4 官方关思考 0.8、开思考 0.95。过低会挤掉正确但概率稍低的细节词，不建议和多个强过滤同时压低。"),
    "top_k": ("候选数量", "Top K", 0, 500, 1, int,
        "每步保留概率最高的 K 个候选。API 是否接受由平台决定。"
        "\nStrata Qwen4 仅支持 1–64，不能用 0 关闭；官方基线 20，本工作台稳定标注起点 40。其他兼容接口的 0 通常表示关闭，但以供应商规则为准。"),
    "min_p": ("相对概率", "Min P", 0.0, 1.0, 0.01, float,
        "剔除概率低于“最高候选概率 × Min P”的 token；0 关闭，1 通常只剩最高候选。"
        "\nQwen4 官方基线 0；有杂词时可单独试 0.02–0.05。过强过滤可能遗漏颜色、纹理或小物体描述，不代表提高识别精度。"),
    "repeat_penalty": ("重复惩罚", "Repeat Penalty", 0.8, 2.0, 0.01, float,
        "乘性调整近期出现 token 的概率。1 为中性，大于 1 抑制重复，小于 1 鼓励重复。"
        "\nQwen4 官方基线 1；循环时可试 1.03–1.08。过高会破坏必要的重复与专有名词。Strata 发送 repetition_penalty，作用窗口由“惩罚窗口”控制。"),
    "frequency_penalty": ("频率惩罚", "Frequency Penalty", -2.0, 2.0, 0.05, float,
        "按 token 已出现次数施加加性惩罚；0 为中性，正值抑制，负值鼓励重复。"
        "\n客观打标建议先用 0，仅发生复读时小幅试 0.1–0.3。可与重复惩罚叠加，叠加过强可能迫使模型换词或偏离图片。Strata 使用惩罚窗口内的计数。"),
    "presence_penalty": ("出现惩罚", "Presence Penalty", -2.0, 2.0, 0.05, float,
        "token 在近期窗口出现过即施加一次加性惩罚，不随出现次数累加；0 为中性。"
        "\n工作台客观打标起点 0；Qwen4 官方关思考基线为 1.5、开思考为 0。官方提示高值可能混用语言或降低表现，需用素材评估。"),
}

SAMPLING_SECTIONS = (
    ("输出与随机性", ("max_tokens", "temperature")),
    ("候选过滤", ("top_p", "top_k", "min_p")),
    ("重复控制", ("repeat_penalty", "frequency_penalty", "presence_penalty")),
)

STRATA_EFFORTS = {"关闭 · Off": "off", "轻度 · Low": "low", "深入 · High": "high", "最高 · XHigh": "xhigh"}
STRATA_EFFORT_LABELS = {value: key for key, value in STRATA_EFFORTS.items()}
SEED_HINT = ("留空：每次请求由内核随机选择。骰子：生成一个固定正整数并填入框中，不是每次自动随机。"
             "\n固定 Seed 有利于对比参数，但跨硬件、版本、图片预处理和并发不保证逐字复现。Strata 固定 Seed 支持 1–2147483647。")

STRATA_PRESETS = {
    "稳定标注": {"max_tokens": 1600, "temperature": 0.2, "top_p": 0.9, "top_k": 40,
                 "min_p": 0.0, "repeat_penalty": 1.05, "frequency_penalty": 0.0, "presence_penalty": 0.0, "seed": 42},
    "平衡反推": {"max_tokens": 2048, "temperature": 0.35, "top_p": 0.9, "top_k": 40,
                 "min_p": 0.0, "repeat_penalty": 1.03, "frequency_penalty": 0.0, "presence_penalty": 0.0, "seed": 42},
    "创意扩写": {"max_tokens": 2400, "temperature": 0.7, "top_p": 0.95, "top_k": 40,
                 "min_p": 0.0, "repeat_penalty": 1.0, "frequency_penalty": 0.0, "presence_penalty": 0.0, "seed": None},
    "Qwen4 官方 · 关思考": {"max_tokens": 2048, "temperature": 0.7, "top_p": 0.8, "top_k": 20,
                 "min_p": 0.0, "repeat_penalty": 1.0, "frequency_penalty": 0.0, "presence_penalty": 1.5, "seed": 42},
    "Qwen4 官方 · 开思考": {"max_tokens": 4096, "temperature": 1.0, "top_p": 0.95, "top_k": 20,
                 "min_p": 0.0, "repeat_penalty": 1.0, "frequency_penalty": 0.0, "presence_penalty": 0.0, "seed": 42},
}

API_CAPTION_START = {"max_tokens": 1600, "temperature": 0.2, "top_p": 0.9, "top_k": 40,
                     "min_p": 0.0, "repeat_penalty": 1.0, "frequency_penalty": 0.0,
                     "presence_penalty": 0.0, "seed": 42}


def validate_sampling_input(values: dict, *, strata: bool = False, keys=None) -> None:
    """Reject invalid task input before normalization can clamp or substitute it."""
    for key in (keys if keys is not None else (*SAMPLING_FIELDS, "seed")):
        raw = values.get(key)
        if key == "seed":
            if raw is None or str(raw).strip() == "":
                continue
            title, low, high, cast = "Seed", 1 if strata else 0, 2147483647, int
        else:
            title, _english, low, high, _step, cast, _hint = SAMPLING_FIELDS[key]
            if key == "top_k" and strata:
                low, high = 1, 64
        try:
            number = float(raw)
            valid = not isinstance(raw, bool) and math.isfinite(number) and low <= number <= high
            if cast is int:
                valid = valid and number.is_integer() and int(raw) == number
        except (ValueError, TypeError, OverflowError):
            valid = False
        if not valid:
            kind = "整数" if cast is int else "数值"
            raise ValueError(f"{title}需要填写 {low}–{high} 的{kind}" + ("，留空表示随机" if key == "seed" else ""))
